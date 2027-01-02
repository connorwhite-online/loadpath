"""
Class-A surface quality as numbers an agent can read: continuity G0..G3 at
every edge, the stripe a zebra or highlight line would show there (offset
and kink, worst over every light direction, in closed form), the curvature
comb of every face, and one pass/fail grade with the place to fix.

All of it is analytic on the B-rep (derivatives of the surface up to the
third, evaluated for every edge sample and face grid point at once with
numpy), not read off pixels or a mesh.

The geometry. At a point of an edge take T (the edge tangent), n (the
outward normal) and d = n x T (square to the edge, in the surface). Write
II for the second fundamental form in the frame (T, d) and W for its matrix
(W_TT, W_Td, W_dd). Across an edge the two faces share the curve, so if
they are G1 their n agree along it and so do W_TT and W_Td (the rate the
normal turns along T). The only freedom left is W_dd, the normal curvature
of the cross-section (the plane through the point square to T: what a
designer's curvature comb across the edge draws):

- G0 = |S_a - S_b| (mm); G1 = angle between n_a and n_b (degrees);
- G2 = |W_dd,a - W_dd,b| (1/mm), and relative to both sides,
  |ka - kb| / (|ka| + |kb|), which is Alias's (R1 - R2) / (R1 + R2) for
  curvatures of one sign;
- G3 = |k'_a - k'_b| (1/mm^2), k' the arclength derivative of the
  cross-section's curvature at the edge. With the surface as a graph over
  its tangent plane the section is x = 0 and k' follows from the third
  derivatives: k' = (3 H[w1,w2] + T3[w1,w1,w1]).n - 3 k (H[w1,w1].d), where
  w1 is d in (u, v), w2 = -(H[w1,w1].T) (T in (u, v)), H and T3 the second
  and third derivative forms (tests/test_classa.py checks it on z = b y^3
  and on a numeric plane section).

The stripes. Any zebra or highlight-line pattern is a level set of a
function f(n) of the normal alone (an isophote n.a, or the angle of the
reflected ray about the lights' axis for a viewer at a distance), so with
gamma = grad_n f its surface gradient is G = -W gamma. A G1 break turns n by
theta about T, so the stripe jumps by theta in the normal (2 theta in the
reflected direction, by the mirror law): worst over lights `stripeOffset =
2 G1`. At G1 the break of curvature moves G only through W_dd:
G_b - G_a = -(k_b - k_a) gamma_d d, and the kink is the angle between
W_a gamma and W_b gamma. Over every gamma that angle is the arctangent of a
ratio of two quadratic forms in gamma; its stationary points are the roots
of one more quadratic form, so the worst kink is found by evaluating the
angle there, at cross-product zeros, on visibility boundaries and
along the principal axes. The four batched quadratics in `stripe_kink`
were checked against separate solves and a dense angular sweep.
A stripe is only seen where the next one is within the part: the
gradient |G| must reach one stripe pitch (2 pi / 16,
the pitch of surfacequality.zebra_image's sheets) over the part's size, so a
direction whose gradient on either side is under that does not count
(near-flat or one-directional curvature shows no stripe to kink). A stripe
that exists on one side only (a plane meeting a cylinder) is a stripe that
ends: the jump in gradient across the edge, at most |k_b - k_a| (G2), adds
`stripeJump` = G2 x size / pitch stripes across the part, and under one
stripe nobody sees a stripe appear or vanish.

The grade. Each threshold has a source; where none is published the
perceptual argument is said. Position and tangent are the published
numbers, curvature is judged by what the eye sees (the stripe), not by a
number nobody publishes.

- G0 <= 0.01 mm: Autodesk Alias help, "Continuity 2: Construction
  Tolerances" ("a typical Maximum Gap Distance would be between 0.01 mm and
  0.001 mm"), and 0.01 mm for class A in patent US 11,941,325. 0.001 mm for
  "A+" (same page, the tight end). Those are for a car body; the limit
  scales with the part (0.01 mm at 4 m, in proportion below, `G0_PER_MM`)
  because a tolerance fixed in mm is looser for a small part.
- G1 <= 0.1 degrees: Alias, same page, "a tangent break of less than 0.1
  degrees will normally not be visible on most products". 0.05 degrees for
  "A+": ImageWare training figure quoted on Eng-Tips (0.001 mm, 0.05 deg)
  and the OEM list in the public "Class A" guideline (DCX 0.05, GM 0.05,
  Ford 0.07, Bertone 0.1, degrees; the excerpt's units are not stated, so
  treat this one as indicative).
- G2: no published number (Alias: "no absolute rules"; its page says a
  failing number is a prompt to look closer). Judged by two stripe
  numbers: no more than one stripe appearing or vanishing (`stripeJump` <= 1)
  and the worst stripe kink <= 1 degree, the orientation difference a person can see between two
  straight lines (about 1 degree in psychophysics, less for a vernier
  offset); a perceptual argument, not a standard. The relative curvature
  deviation is reported with it for the Alias comparison.
- G3 (class "A+" only): "G3 across the patches is often used to achieve
  highlight quality" (Alias, Curvature Continuity in Surface Modeling).
  The comb's slope break, drawn the way Alias auto-scales it (its tallest
  tooth is `COMB_HEIGHT` of the part size), must be under the same 1 degree.
- Wiggles: a face whose iso-curve has three significant curvature extrema
  (two bumps on a comb) has a wobble no reflection hides. "Significant":
  the turning the extremum pair adds, change in curvature times the length
  between them, exceeds the stripe kink above (1 degree): a ripple that
  bends the stripe by what the eye sees. A closed iso-curve (a tube's
  section, a periodic face) is allowed four: what closure forces is not a
  wiggle, and every closed plane curve that is not a circle has at least
  four curvature extrema (the four-vertex theorem), so an ellipse has
  exactly the four and a ripple on it makes six (`face_metrics`).
- Bumps: an isolated bump may stay within that count, so a turn of the
  surface that cancels itself, direction and place, is read whole and held
  to the same 1 degree (`_bump`).
- Design creases are not judged: an edge whose G1 exceeds `crease_deg`
  (default 10 degrees; a design-intent switch, not a standard) or one in
  the explicit `creases` list is counted and listed, not graded.

`check(shape)` returns {"pass", "class", "target", "worst": {metric: {value,
limit, point, faces, edge}}, "failures": [...], "counts", "creases",
"thresholds", "size", "seconds"} (`detail=True` adds every edge and face).
Faces that are not B-splines are evaluated through OpenCascade's adaptor,
sample by sample (still correct, slower). A face's comb grid spans the box
of its own outline and grades only the points on the face (a rectangle
trimmed under a star point's cap answers for what it keeps). At a collapsed
boundary the meridian keeps its one-sided normal and curvature derivative,
checked on an exact rational octant of a translated, rotated sphere.
Collapse is measured within each parameter direction, checked on a long
panel with a transverse ripple under two knot scalings.
Shared tangents across normal sections are checked against separate
directions on skew patches and the disjoint Carrera cuts.
Fused section projections are checked against individual directions on
mixed jets and the vectorized calculation on six reopened Carrera patches.
Single-direction seam frames and projections are checked against NumPy
on skew and singular charts and on reopened Carrera joins.
The fused edge frame assumes XYZ rows and retains NumPy's order of
products and sums. Checked on reversed and skew charts and Carrera
stripe peaks after STEP readback.
Edge maxima use the first tied site in probe order. Checked against
per-edge NumPy reductions on uneven runs and reopened Carrera joins.
Grid normal writes use XYZ summation order, checked against NumPy
on the reopened Carrera windows and at singular tangents.
Reusing span boundaries and side probes assumes unchanged oriented joins.
Checked against fresh sampling on a multi-span quintic and reopened Carrera joins.
While screening one unchanged face, its evaluator and UV outline are
shared across densities. Its UV classifier and validated trim boxes
are reused with fresh queries at every density. Checked against separate
grids on a perforated sheet, bowed spline trims with varying pole
counts and the reopened Carrera trims.
Sharing a classification along a clear run of a straight trim grid is
checked against pointwise OCCT on diagonal cuts and the Carrera trials.
Classifying a clear grid interior from one site is checked on a hole
between stations and against pointwise queries on reopened Carrera faces.
Endpoint-only positions in polynomial comb screening are checked against
full grids on translated and collapsed patches and the Carrera trials.
Adaptive comb stations assume sorted spline knots. Checked against
span-by-span spacing on unequal, repeated and trimmed knots, a dent
across a periodic STEP seam and the reopened Carrera panels.
Checked one-sided derivatives after periodic shifts against cubic
span derivatives, control polygon angles and reopened Carrera joins.
Open comb derivatives are checked against full grids at one-sided knots
and on partial sections of six reopened Carrera windows.
Deferring mixed third derivatives in comb reports is checked against
full derivatives on collapsed patches and the reopened Carrera panels.
Skipping the exterior of a regular curvature grid is checked against
directional frames on a steep notched spline and reopened Carrera trims.
Stripwise curvature reports are checked against whole grids on translated
patches and reopened Carrera panels, including rational reparameterizations
and the marker locations.
The optional second turn walk for fitting is checked against a subdivided
comb and the reopened Carrera glass. It does not enter reported grades.
Its confirmation indices were checked on overlapping reversal intervals,
flat rests and threshold cases in both directions.
Replaying only rows with a different reversal reference is checked
against both full walks, including flat rests and the Carrera trials.
Using strided speeds and shared parameter intervals in fitting is checked
against explicit arc lengths in both directions and the Carrera trials.
Early rejection in pass/fail screens is checked against the full
peak on separated bumps, late turns and the joined Carrera windows.
Batching the net turn across a bump's right endpoints is checked
against scalar windows on uneven sections and the joined Carrera trials.
The ordered bump search is checked against the full calculation on
uneven sections, trimmed and closed rows and the Carrera fitting trials.
Dense section scans are checked against full curvature grids on open
splines, rational patches and the six reopened Carrera windows. Paired
walks are checked against scanning from each end separately.
Streaming transverse speed bounds are checked against full section
medians on tapered patches and dense cuts on the Carrera windshield.
Sharing the best score across directions is checked against separate
searches on the Carrera grids and on ties below the grade limit.
Scanning inwards from both edges is checked against row order on
Carrera fits and on tied peaks in different trimmed stretches.
The Bernstein bounds for windows sharing either endpoint are checked
against individual window scores, near ties and the joined Carrera grids.
The Horner screen is checked against expanded cubic integrals on
uneven sections, nearly tied scores and the joined Carrera grids.
The long-window chord bound is checked against full scores on uneven
and closed sections and on dense cuts across the reopened Carrera windshield.
Testing form before the expanded integral is checked against the full
search on uneven and closed sections, near ties and dense sections
of the reopened Carrera windshield.
Paired residual extrema are checked against a serial scan on uneven
windows and against the original bump search on six reopened Carrera faces.
Block bounds for the form comparison, including the cubic sampled at
the three lobe stations, are checked against full station walks on
uneven sections and the dense reopened Carrera windshield.
Early bump rejection during polish is checked against full adaptive
reports on near-edge lobes and the guarded Carrera windshield trials.
Panel size on knot-aligned trims is checked against an analytic peak,
a mixed shell with an unchanged join and segmented Carrera STEP patches.
Sharing a straight trim between sizing and combs is checked against
separate inspections on a moving peak and the reopened Carrera trims.
Sharing shell evaluators across sizing, edges and successive comb grids
is checked against independent reports on a split paraboloid and the
reopened joined Carrera windows.
Within one grade, spline compounds can also share each placed face's
geometry. Checked against separate grid walks on reversed, nested
panels and the reopened Carrera body.
Oblique trim sizing is checked against analytic edge and interior extrema
and independent OCCT derivatives on reopened Carrera panels.
At a trim bound on a B-spline knot, each face takes its own side's derivatives,
checked on a truncated quadratic and cubic split at the knot. Interior
cuts are checked on flat and rippled L-shaped faces and reopened Carrera
patches with a controlled change outside the trim.
The stripe scale is checked on a trimmed parabola and on an unevenly
knotted bicubic with an interior peak between its knots.
Small multi-span panels are checked on a short-span crown that changes
a distant join's grade after STEP export and on reopened Carrera shells.
Single polynomial spans are checked on competing Chebyshev peaks before
and after knot insertion and independent STEP extrema on split Carrera cells.
Ridge reduction is checked on oblique parabolic cylinders and tilted bowls.
Directional subdivision is checked on a full-width ridge before and
after knot insertion and on a shallow transverse trough.
Shared Bézier extraction is checked on repeated quartic and quintic
knots, a sewn STEP ridge and the reopened Carrera windows.
Trimmed polynomial panels with identical degree and knot bytes share
only the insertion matrix. Checked on moving peaks and reopened
Carrera cuts with different outlines.
Bernstein extraction at C0 knots and higher degrees is checked against
direct spline evaluation, analytic STEP ridges with reversed pcurves
and OpenCascade extrema on split Carrera sections.
Low-degree spans are checked on twisted rulings, biquadratic peaks
and the same Carrera sections with linear and quadratic cross sections.
Polynomial crops and small support overruns are checked against
short-span STEP peaks and independent extrema searches on trimmed
Carrera patches. Corner gaps are assumed to close within their endpoint boxes.
Full and cropped positive-weight rational rectangles are checked against
analytic STEP ridges, a single-span peak compressed near a corner and
independent OpenCascade extrema on reparameterized sections.
Rational rim overhangs are checked on bowed bilinear faces with known
peak positions and reopened Carrera cells with varying transverse speed.
Refitted trims that cross the knot range are checked on oscillating
cubics and on opposing bowed rims after a second STEP transfer.
Extended end spans are checked against direct polynomial evaluation and
an independent homogeneous search on those cells after STEP transfer.
Rim positions on unresolved overhangs are checked against exact extrema
on knot-split planes and parabolic cylinders with bowed opposite edges.
Fallback edge bounds are checked on narrow cubic spans, including
transformed instances and reopened STEP panels. Trim envelopes are
checked against oblique cuts with known extrema and a sewn curvature
jump on either side of the stripe limit after STEP transfer. Vertex
bridges are checked on refitted STEP trims against analytic peaks
and on bowed gaps that leave the common vertex tolerance.
Edge peak bounds are checked on tilted parabolas and against independent
signed extrema on reopened Carrera cells with quadratic and cubic trims.
Positive excess above the inset box is checked on rational parabolas
with oscillating rims and asymmetric cubic trims after STEP transfer.
Local trim bounds are checked against stationary points on parabolic
cylinders with unequal parameter speeds and oscillating cubic edges,
including knots inserted at the stationary points.
The interval search for competing trim peaks is checked against dense
hull intersections on disjoint spans and rotated Carrera cells.
Straight trim loops beyond the end knots are checked on rational saddles
with known corner extrema and the reopened Carrera roof and door cells.
Local UV gap bounds are checked on sloping and bowed trims, diagonal
corner gaps and reopened rational crops from the joined Carrera panels.
Outer hulls and diagonal uncertainty are checked against a quadratic
peak, a curved trim on a tilted plane and asymmetric Carrera trims
before and after STEP transfer.
Extended linear trims are checked on reversed STEP joins with known
peak heights and diagonals.
Wider rational crops are checked against independent pcurve derivative
roots on refitted STEP ridges and reopened asymmetric Carrera trims.
An affine bound on a clipped corner is checked on tilted rational
planes with known extrema and against the reopened Carrera trim curves.
Projecting kernel bounds onto the inner and outer crop enclosures
is checked on sloping rational planes and reopened Carrera trims.
Narrow fallback intervals are checked against analytic corner and
rim extrema on tilted planes and the imported Carrera edge curves.
Pruning enclosed crop estimates is checked against eager evaluation
on translated shells and sewn strips from the reopened Carrera panels.
In-place spline recurrences are checked against NumPy on repeated
knots, one-ulp cuts and the reopened Carrera strips.
Stripe directions from packed shape operators are checked against
matrix products, a signed-zero limit and the reopened Carrera joins.
A component bound on stripe visibility is checked against the full
direction search on reopened Carrera trims and at the visibility limit.
A closed face's seam is checked on both pcurves, tested on a clamped
tube with a tangent break after STEP export.
Interior seam samples require a regular cross-section frame, checked on
a STEP fold whose transverse parameter speed vanishes at the join.
On B-spline faces we also probe internal span boundaries, sparse spans
and the ends of split or high-degree joins. Checked on a STEP curvature
jump between well-sampled spans, a smooth quintic tangent peak, end
breaks before and after knot insertion, edited Carrera joins and nonlinear
pcurves, including a C4 bump hidden inside one continuity interval.
On lower-degree polynomial Bézier boundaries, a rapid drop in the
transverse second derivative also suggests an end probe. Checked on
quadratic through quartic graphs and against STEP derivatives on
interpolants of Carrera cells with third-row edits. Transverse trims
use the retained span, checked on a one-sided quadratic knot and
against STEP readback of the same Carrera joins on extended supports.
For joins near the stripe limit, a clamped end-basis model can request
another interior measurement. Assume geometric weights for the rational
prediction only. Checked against analytic power laws and independent
STEP derivatives on polynomial and reparameterized Carrera cells.
A native plane contributes zero normal curvature to either model,
checked on tangent spline joins against equivalent flat STEP patches.
Between samples, a local quadratic fit suggests a probe only. Checked
on analytic curvature peaks and third-row edits to reopened Carrera trims.
A cubic between two flanking samples also suggests sites for asymmetric
peaks. Checked on cubic graphs and curved STEP joins with edited poles.
The same fits separately probe visible stripe angles, checked on analytic
turns and against direct STEP derivatives at Carrera body scale.
Near an end, probe for a clamped change in transverse curvature and
for square-root motion of a stripe visibility boundary. Checked on
analytic STEP graphs and against direct derivatives on trimmed Carrera joins.
For changing stripe visibility, interpolate signed principal curvatures
in distance along the join. Sample on either side of each predicted
crossing as for a sparse spline span. Checked on analytic saddles and
against independent light sweeps on reweighted Carrera trims.
If a stripe is hidden at some or all samples, fit the smaller of
the two peak gradient magnitudes along the join. The curvature can
stay smooth where the turn cuts off. Checked on shifted analytic
graphs and Carrera STEP trims with a short interval of visibility.
For rational joins also fit in chord distance, assuming a locally
fractional linear parameter map. Checked on reweighted STEP joins.
For both polynomial and rational splines, a parabolic normal section
suggests a fit in affine arc length, checked on shifted analytic
sections and edited Carrera STEP joins.
The strongest turn can lie away from this peak. Estimate the
visible interval from a local polynomial in distance, checked on
graphs with varying transverse curvature and reopened Carrera trims.
Near the cutoff, expanding the turn about a principal direction
predicts its displacement from the curvature peak. Checked on
offset parabolic graphs and reweighted Carrera roof and hood joins.
End gaps use the same affine coordinate and a secant estimate of
the visibility cutoff. Checked on bicubic peaks near both vertices
and on STEP trims with transverse curvature changes near the ends.
Near-knot curvature peaks are checked on a widening strip and against
direct STEP derivatives on Carrera joins with varying transverse speed.
Polynomial end probes assume affine transverse speed to suggest sites,
checked on biquadratic graphs and reparameterized Carrera cells,
including partial STEP edges and interior isoparametric cuts.
Piecewise speed estimates are checked on opposing ramps across
degree-fold knots and direct STEP derivatives on split Carrera cells.
Interior speed probes use a cubic model of the speed derivative
to separate nearby dips. Checked on sheared polynomial and rational
graphs and against independent STEP derivatives on reparameterized
Carrera joins with one or two dips per piece, including a minimum
after an initial rise in speed. Clamped derivatives at low speeds
are checked on a smooth parabolic cylinder and against extended
precision normal sections of compressed Carrera cells. Along-edge
blending is checked on an analytic graph with a rotating tangent
plane and against the stored coefficients of reopened STEP joins.
Single-span Bezier weights are checked against the general recurrence
on unit and shifted intervals, including extrapolated sites.
Mixed derivatives of the transverse pole differences are checked on
a sheared biquadratic and against normal sections of reopened STEP joins.
Projecting nearly parallel pole steps before rounding is checked on
reversed and reweighted graphs and compressed Carrera STEP joins.
Integer span weights are checked against rational de Boor evaluation
with shifted, repeated and nonuniform knots.
Cancellation within the velocity blend is checked on rotating tangent
planes with analytic curvature rates on both sides of the comb limit.
The compiled selection of slow sites is checked against NumPy at
both clamped ends and on reopened STEP joins with uneven speeds. Locally removing
tangential acceleration and jerk is checked against analytic rates on
opposing charts, including weighted and reversed STEP joins. Compiled transverse
rates are checked against NumPy on sheared and weighted traces and
by replaying the probe locations and grades on those STEP pairs.
Weight-aware probes are checked on full and trimmed rational STEP joins
with known end and interior peaks. Tests cover curvature peaks shifted
by transverse speed on uniform and varying boundaries and opposing weight
progressions on split Carrera cells before and after knot insertion.
Degree elevation is checked against analytic peaks and independent
STEP derivatives on the same cells.
Probes for monotone and nonmonotone weights are checked against analytic
rational basis maxima and direct STEP derivatives on edited Carrera joins.
Sharing the roots of identical weight functions within an inspection is
checked against separate solves on the resegmented Carrera windows.
The shared weight value and slope evaluation is checked against SciPy
at repeated knots and on clipped and reversed intervals.
Periodic span probes are checked on shifted seam crossings, a reopened
quintic tube and trimmed periodic copies of the six Carrera windows.
A narrow diagonal trim checks that a grid of isolated points cannot be
graded as a smooth set of sections. Open comb grids are checked against
the same rows with a trimmed end, including turns at the angular limit.
Panel grid masks with propagation along both axes are checked against
pointwise classification on notched, perforated and oblique sheets,
at a tiny hole and a trim tip, and on the disjoint Carrera panels
before and after STEP import.
Shared comb normals are checked against directional frames on a
rational patch and at collapsed sphere poles.
The regular-grid comb shortcut is checked against the directional
calculation on skewed patches and every trial of six Carrera window fits.
Trimmed combs and curvature rates are checked on a notched patch and
the reopened disjoint Carrera faces.
Batching open stretches between trim gaps is checked against individual
walks on split ripples, flat rests and the disjoint Carrera panels.
Sharing a mesh projection across directions is checked against independent
curvature and offset calls on notched patches and reopened Carrera cells.
Dense mesh interpolation is checked against known barycentric weights on
a saddle and the array calculation on reopened Carrera cells.
Direct assembly of mesh shape operators and per-component vertex sums
are checked against six-row solves on skew and collapsed triangles
and against the original tensors on the full Carrera assembly.
The batched reference grid is checked against whole-mesh filings on
that assembly and on the four reopened Carrera reference windows.
Thin and collinear reference facets are checked against known closest
points and interpolated tensors in every corner order.
Mesh curvature at a closest edge or vertex is checked on a skew triangle
in cyclic orders and against projected points on the Carrera reference meshes.
The uncompiled triangle search is checked on long cylinder strips and
against independent plane and segment projections on the Carrera windows.
Ties with collapsed facets are checked on a shared edge with a known
signed offset, including candidates in different search blocks.
The streaming ripple scan is checked against known crossings and the
array calculation on gapped sections and reopened Carrera windows.
Full rectangular comb reports are checked against individual walks on
analytic graphs and the reopened joined Carrera windows.
Open-grid screening counts are checked against full section walks at
the angular threshold, across flat rests and on the same Carrera trials.
Counting without recording turn indices is checked against full walks
on late reversals, tied trimmed sections and reopened Carrera panels.
The early pass for open span grids is checked against the full range
and rest tests on reversed, unequal sections and both Carrera probe sets.
Reusing grid basis rows on a fixed polynomial graph is checked against
fresh OpenCascade faces on changing height nets and the Carrera trials.
Paired basis reuse during backtracking is checked against fresh evaluators
on moving polynomial nets and the disjoint Carrera trims.
Reusing validated identity splines assumes identical knot bytes, degree
and pole count. Checked on reopened Carrera joins and repeated knots.
Dense basis rows share one span per site and are checked against SciPy
identity splines at repeated knots, both limits and extrapolated sites.
Dense polynomial v sums are checked against NumPy contractions on
translated nets, both sides of a crease and reopened Carrera trims.
Local spline derivatives for paired probes are checked against the dense
tensor evaluator on repeated knots, extrapolated points, periodic seams
and reopened STEP faces. The quintic specialization is checked against
dense polynomial and rational derivatives and six reopened Carrera panels.
The joint position and tangent pass is checked against the higher-order
recurrence for unequal degrees, both sides of a crease and visible Carrera rays.
Shared basis and slope rows are checked against SciPy at repeated knots.
Unit cubic Bézier rows are checked through third order against the
general recurrence and in ray-refined views of six Carrera STEP fixtures.
Paired bi-6 cap probes are checked against the general contraction and
ray-refined views of six reopened Carrera test solids.
The coordinate sums for curvature and its rate are checked against separate
homogeneous components and the original sums on six reopened Carrera panels.
The rational quotient through third order is checked against the NumPy
recurrence on both sides of a knot and on degree-elevated Carrera STEP joins.
Paired u contractions are checked against separate rows on rational and
polynomial splines, and against the 163 reopened Carrera trims.
Trimmed reflection grids are checked against paired probes across an
opening, at a collapsed tangent and on reopened Carrera faces.
Resuming within a trimmed row is checked against whole batches on
polynomial and rational panels with a hole.
Sharing geometry across grades is checked against separate evaluations
on reopened Carrera panels and a join that fails only at finer spacing.
Grouping seam derivatives by edge is checked against individual face
batches at both limits of a crease and on reopened Carrera joins.
Shared span probes are checked against analytic tangent and curvature
breaks between staggered knots and edited copies of reopened Carrera panels.
Batching stripe directions is checked against a dense sweep, analytic
visibility boundaries and individual directions on reopened Carrera joins.
Compiled rest splits were checked against the original arclength walk
on reopened Carrera panels and unequal legs at the angular threshold.
Combined form and reference checks were tested with known ripples
on a reopened Carrera roof cell.
Reference ripples across a trim were checked against a seven-sample
crest on a reopened STEP cylinder and shifted seams on a tire control.
Open-arc ripple fits were checked against NumPy least squares on
reopened Carrera panels and rank-deficient sections.
Reference arc lengths were checked on reparameterized planes and
against Gauss integration of STEP tangents on six Carrera windows.
The compiled interval walk was checked against NumPy in both grid
directions, including uneven and reversed sections.
Intact rings were checked against periodic offsets and their integrated
curvature profiles under rotations of the STEP seam.
Bumps across a trimmed seam were checked against the same open arc
at different seam positions and against separately sampled STEP cuts.
Shared mirror samples were checked against separate projections on
a notched face and reopened Carrera panels in two parameterizations.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cache, cached_property, lru_cache

import numpy as np
from numba import njit
from numba.extending import register_jitable

from .closestjit import _THIN, _thin_point, _thin_weights
from .surfacing import _PANEL_LAYOUTS

STRIPE_PITCH = 2.0 * np.pi / 16.0      # rad of reflected direction between stripes (zebra_image sheets)
COMB_HEIGHT = 0.05                     # the comb's tallest tooth, as a share of the part size (Alias auto-scale)
G0_PER_MM = 0.01 / 4000.0              # mm of gap allowed per mm of part: 0.01 mm on a 4 m car body
KINK_DEG = 1.0                         # stripe / comb kink the eye sees (perceptual, see docstring)
SINGULAR = 0.3                         # iso-curve speed under this share of its direction's median: a collapsed corner
INVISIBLE_TANGENT_DEG = 0.1            # Alias: a tangent break below this is not visible
EXTREMA_OPEN = 2                       # significant curvature extrema an open iso-curve may have: one bump, one dip
SPAN_STATIONS = 4                      # comb stations per shortest knot span (`_comb_stations`)
MIN_STATIONS = 12                      # ... and never fewer across a face
_BUMP_REFINEMENT = 4                   # double twice on a sublimit bump
EXTREMA_CLOSED = 4                     # ... a closed one: the four every non-circle closed curve has (four-vertex theorem)

CLASSES = {
    "A": {"G0": 0.01, "G1": 0.1, "kink": KINK_DEG, "G3kink": None},
    "A+": {"G0": 0.001, "G1": 0.05, "kink": KINK_DEG, "G3kink": KINK_DEG},
}
_ORDER = ["A+", "A"]
SOURCES = {
    "G0": "Autodesk Alias help 'Continuity 2: Construction Tolerances' (0.01-0.001 mm); US 11,941,325 (0.01 mm)",
    "G1": "Alias help (0.1 deg not visible); ImageWare via Eng-Tips and the OEM list of the public Class A guideline (0.05 deg)",
    "kink": "perceptual: orientation difference of two lines a person sees (about 1 deg); no published curvature number",
    "G3kink": "Alias 'Curvature Continuity In Surface Modeling' (G3 for highlight quality); same 1 deg perceptual limit",
}

_DERIV = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]


# ---- evaluating a face, in batches -----------------------------------------

def _arr(a, kind=float):
    return np.array([a.Value(i) for i in range(a.Lower(), a.Upper() + 1)], kind)


_PANEL_DEGREES = (5, 5)  # fit_panel_grid and fit_scattered_panel
_CAP_DEGREES = (6, 6)    # subdg2 caps


@njit(cache=True, inline="always")
def _unit_cubic_rows(x, W, order):
    """Single clamped span [0, 1]. Keep the recurrence's order of sums."""
    # All knot differences are one. Build the quadratic Bernstein row
    # once for both the cubic values and the adjacent slope differences.
    a, b = 1. - x, x
    u, v, w = a*a, b*a + a*b, b*b
    W[0, 0], W[0, 1], W[0, 2], W[0, 3] = a*u, b*u + a*v, b*v + a*w, b*w
    if order >= 1:
        du, dv, dw = 3.*u, 3.*v, 3.*w
        W[1, 0], W[1, 1], W[1, 2], W[1, 3] = 0. - du, du - dv, dv - dw, dw
    if order >= 2:
        du, dv, dw = 3.*(0. - 2.*a), 3.*(2.*a - 2.*b), 3.*(2.*b)
        W[2, 0], W[2, 1], W[2, 2], W[2, 3] = 0. - du, du - dv, dv - dw, dw
    if order >= 3:
        W[3, 0], W[3, 1], W[3, 2], W[3, 3] = -6., 18., -18., 6.


@njit(cache=True, inline="always")
def _span_derivatives(t, p, x, W, order=None):
    """Fill the p+1 active basis values and their derivatives at x."""
    if order is None:
        order = W.shape[0] - 1
    if (p == 3 and len(t) == 8 and t[0] == t[3] == 0. and t[4] == t[7] == 1.
            and t.dtype == W.dtype == np.dtype(np.float64)):
        # Match the promotion in x - lo even for a single-precision site.
        _unit_cubic_rows(np.float64(x), W, order)
        return 0
    # Search just the interior knots. Equality selects the right span
    # even at a repeated knot. The outer spans extend to extrapolated x.
    span, stop = p, len(t) - p - 1
    while stop - span > 1:
        mid = (span + stop) // 2
        if x < t[mid]:
            stop = mid
        else:
            span = mid
    # Every denominator below spans this interval. Check it once so
    # the batched evaluator can use branch-free NumPy division.
    if p and t[span] == t[span + 1]:
        raise ZeroDivisionError("empty spline span")
    W[0, 0] = 1.
    for k in range(1, p + 1):
        # Each denominator contains the chosen nonempty span. The k-th
        # degree basis derivative is a difference of degree k-1 terms.
        # For d > 0, row d can only feed row d + (p - k) at degree p.
        # Skip rows above the requested order, then descend so row d-1
        # still holds degree k-1. Values (row zero) are always needed.
        highest = min(k, order - (p - k))
        for d in range(highest, 1, -1):
            carry = 0.
            for j in range(k):
                lo, hi = t[span + 1 - k + j], t[span + 1 + j]
                value = k * W[d-1, j] / (hi - lo)
                W[d, j] = carry - value
                carry = value
            W[d, k] = carry
        # Value and first derivative both consume the old value row.
        # Read it once, keeping the multiply before the slope division.
        carry = slope = 0.
        for j in range(k):
            lo, hi = t[span + 1 - k + j], t[span + 1 + j]
            if highest > 0:
                first = k * W[0, j] / (hi - lo)
                W[1, j] = slope - first
                slope = first
            value = W[0, j] / (hi - lo)
            W[0, j] = carry + (hi - x) * value
            carry = (x - lo) * value
        W[0, k] = carry
        if highest > 0:
            W[1, k] = slope
    return span - p


@njit(cache=True, error_model="numpy")
def _fill_basis_rows(knots, p, sites, W, rows):
    """Scatter the active columns of an identity spline into zeroed dense rows."""
    for i, x in enumerate(sites):
        if not np.isfinite(x):
            return False
        start = _span_derivatives(knots, p, x, W)
        for a in range(min(p + 1, W.shape[0])):
            for j in range(p + 1):
                value = W[a, j]
                # A nonfinite term can affect even zero coefficients in
                # SciPy's dot product. Leave that case to SciPy.
                if not np.isfinite(value):
                    return False
                rows[a, i, start + j] = 0. + value  # match the sum's signed zero
    return True


@njit(cache=True, fastmath={"contract"})
def _contract_u(A, U, i, j, a, X, degrees, dX):
    p, q = _PANEL_DEGREES if degrees is None else (_CAP_DEGREES if len(degrees) == 0 else degrees)
    # Allow fused multiply-add as in the dense U @ A contraction.
    # Accumulate two consecutive derivative orders from the same
    # controls when both are needed. Keep each sum in pole order.
    rational = A.shape[2] == 4
    for l in range(q + 1):
        x = y = z = w = 0.
        dx = dy = dz = dw = 0.
        for m in range(p + 1):
            t = U[a, m]
            px, py, pz = A[i+m, j+l, 0], A[i+m, j+l, 1], A[i+m, j+l, 2]
            x += t * px
            y += t * py
            z += t * pz
            if rational:
                w += t * A[i+m, j+l, 3]
            if dX is not None:
                dt = U[a+1, m]
                dx += dt * px
                dy += dt * py
                dz += dt * pz
                if rational:
                    dw += dt * A[i+m, j+l, 3]
        if dX is not None:
            dX[l, 0], dX[l, 1], dX[l, 2] = dx, dy, dz
            if rational:
                dX[l, 3] = dw
        X[l, 0], X[l, 1], X[l, 2] = x, y, z
        if rational:
            X[l, 3] = w


def _paired_derivatives(A, tu, tv, u, v, order):
    """Contract only the active knot cell, with one workspace per batch."""
    p, q = len(tu) - A.shape[0] - 1, len(tv) - A.shape[1] - 1
    c = A.shape[2]
    # Allocate once in NumPy so the first probe batch need only compile
    # the numerical loops and not the array constructors.
    # Derivatives above the degree stay zero, including for rational
    # splines whose final Euclidean derivatives may still be nonzero.
    U = np.zeros((order + 1, p + 1))
    V = np.zeros((order + 1, q + 1))
    X = np.empty((q + 1, c))
    Y = np.empty_like(X) if order else X
    out = np.empty(((order + 1)*(order + 2)//2, len(u), c))
    # Distinct argument types give Numba constant bounds for the two
    # common support widths. Keep one general signature for other pairs.
    degrees = (p, q)
    if degrees == _PANEL_DEGREES:
        degrees = None
    elif degrees == _CAP_DEGREES:
        degrees = ()
    # Specialize the panel and cap position/tangent pass as well. Other
    # orders share a kernel, including the position-only case where
    # the second workspace is never read or written.
    _fill_paired(A, tu, tv, u, v, U, V, X, Y, out, degrees,
                 None if not degrees and order == 1 else order)
    return out


@njit(cache=True, error_model="numpy")
def _fill_paired(A, tu, tv, u, v, U, V, X, Y, out, degrees, order):
    p, q = _PANEL_DEGREES if degrees is None else (_CAP_DEGREES if len(degrees) == 0 else degrees)
    if order is None:
        order = 1
    c = A.shape[2]
    for n in range(len(u)):
        i = _span_derivatives(tu, p, u[n], U, order)
        j = _span_derivatives(tv, q, v[n], V, order)
        if order == 1:
            _contract_u(A, U, i, j, 0, X, degrees, Y)
            # Combine both u rows in one pass along v, keeping each
            # sum in pole order, including the weight of a rational net.
            for k in range(c):
                pos = du = dv = 0.
                for l in range(q + 1):
                    pos += V[0, l] * X[l, k]
                    du += V[0, l] * Y[l, k]
                    dv += V[1, l] * X[l, k]
                out[0, n, k], out[1, n, k], out[2, n, k] = pos, du, dv
            continue
        # Pair rows 0 and 1, then 2 and 3. An unpaired last row
        # needs only X. Each row still has its own v derivatives.
        for a in range(0, order + 1, 2):
            if a == order:
                _contract_u(A, U, i, j, a, X, degrees, None)
            else:
                _contract_u(A, U, i, j, a, X, degrees, Y)
            _contract_v(V, X, out, n, a, order, q, c)
            if a < order:
                _contract_v(V, Y, out, n, a+1, order, q, c)


@njit(cache=True, inline="always")
def _contract_v(V, X, out, n, a, order, q, c, first=0):
    for b in range(first if a == 0 else 0, order - a + 1):
        row = (a+b)*(a+b+1)//2 + b - first  # _DERIV order
        # Read each v basis value once for all coordinates. Keep
        # the original summation order for each, including weight.
        x = y = z = w = 0.
        for l in range(q + 1):
            t = V[b, l]
            x += t * X[l, 0]
            y += t * X[l, 1]
            z += t * X[l, 2]
            if c == 4:
                w += t * X[l, 3]
        out[row, n, 0], out[row, n, 1], out[row, n, 2] = x, y, z
        if c == 4:
            out[row, n, 3] = w


@njit(cache=True)
def _fill_trim_grid(A, tu, tv, u, v, inside, out, degrees, start, spans, V, offset):
    """Fill a block of retained sites and return the next flat grid index."""
    p, q = _PANEL_DEGREES if degrees is None else degrees
    c = A.shape[2]
    U = np.zeros((4, p+1))
    X = np.empty((4, q+1, c))
    n = 0
    first, column = divmod(start, len(v))
    for r in range(first, len(u)):
        previous = -1
        for s in range(column if r == first else 0, len(v)):
            if not inside[r, s]:
                continue
            if previous < 0:
                i = _span_derivatives(tu, p, u[r], U, 3)
            if spans[s] < 0:
                spans[s] = _span_derivatives(tv, q, v[s], V[s], 3)
            j = spans[s]
            # At fixed U all sites in a V span use the same poles,
            # even across a hole. Preserve the separate V sums: a
            # fused product can turn a zero tangent into a finite area.
            if j != previous:
                _contract_u(A, U, i, j, 0, X[0], degrees, X[1])
                _contract_u(A, U, i, j, 2, X[2], degrees, X[3])
                previous = j
            for a in range(4):
                _contract_v(V[s], X[a], out, n, a, 3, q, c, offset)
            n += 1
            if n == out.shape[1]:
                return r*len(v) + s + 1
    raise ValueError("too few retained grid sites")


@njit(cache=True)
def _paired_xyz(B, X):
    """Contract each dense v row with the u result at the same site."""
    out = np.empty((len(B), 3))
    for i in range(len(B)):
        x = y = z = 0.
        # Share each weight across coordinates. Keep the einsum pole
        # order and separate multiply and add, including at zero weights.
        for j in range(B.shape[1]):
            w = B[i, j]
            x += w * X[i, j, 0]
            y += w * X[i, j, 1]
            z += w * X[i, j, 2]
        out[i, 0], out[i, 1], out[i, 2] = x, y, z
    return out


# Both axes of the same panel layouts as the fitting cache. Keep the
# combined knot keys and coefficient templates within one matrix budget.
_BASIS_AXES = 2 * _PANEL_LAYOUTS


@lru_cache(maxsize=_BASIS_AXES, typed=True)
def _identity_template(knots, degree, count):
    """Validate a layout once with SciPy. Never expose the cached array."""
    from scipy.interpolate import BSpline

    return BSpline(np.frombuffer(knots), np.eye(count), degree).c


def _identity_basis(knots, degree, count):
    from scipy.interpolate import BSpline
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    size = knots.nbytes + count**2 * np.dtype(float).itemsize
    if knots.ndim != 1 or knots.dtype != float or size * _BASIS_AXES > _BASIS_CACHE_MAX_ENTRY:
        return BSpline(knots, np.eye(count), degree)
    # construct_fast requires contiguous doubles. Give each evaluator
    # its own spline and coefficients, even when both axes match.
    coeff = _identity_template(knots.tobytes(), degree, count)
    return BSpline.construct_fast(np.ascontiguousarray(knots), coeff.copy(), degree)


@njit(cache=True)
def _wrap_parameters(x, knots, period):
    """Map to one period while preserving the span of each original probe."""
    lo, hi = knots[0], knots[-1]

    def seam(turn):
        # Adding hi - lo back to lo need not recover the stored knot.
        return hi if turn == 1 else lo + turn * period

    for i, t in enumerate(x):
        if lo <= t < hi:
            continue
        # Division can round a seam's neighbour into the next period.
        turn = np.floor((t - lo) / period)
        if t < seam(turn):
            turn -= 1
        elif t >= seam(turn + 1):
            turn += 1
        shift = turn * period
        # Compare in the trim chart, just as _periodic_knots generated
        # the stations. Subtracting first can put 1.1 to the right of .1.
        a, b = 0, len(knots) - 1
        while b - a > 1:
            mid = (a + b) // 2
            if knots[mid] + shift <= t:
                a = mid
            else:
                b = mid
        u = t - shift
        if t == (seam(turn) if a == 0 else knots[a] + shift):
            u = knots[a]
        elif u <= knots[a]:
            u = np.nextafter(knots[a], knots[b])
        elif u >= knots[b]:
            u = np.nextafter(knots[b], knots[a])
        x[i] = u


class _BSplineFace:
    """Derivatives up to order 3 of a (rational, periodic or not) B-spline
    surface at many (u, v) at once. Tensor grids reuse whole basis rows.
    Large batches of paired parameters use local spline support."""

    def __init__(self, surf, bounds=None):
        self.bounds = bounds
        self.wrap = None
        if surf.IsUPeriodic() or surf.IsVPeriodic():
            # a periodic face's pcurves may sit a period out: wrap them into the first period
            self.wrap = ((surf.UKnot(surf.FirstUKnotIndex()), surf.UPeriod()) if surf.IsUPeriodic() else None,
                         (surf.VKnot(surf.FirstVKnotIndex()), surf.VPeriod()) if surf.IsVPeriodic() else None)
            surf = surf.Copy()
            surf.SetUNotPeriodic()
            surf.SetVNotPeriodic()
        self.p, self.q = surf.UDegree(), surf.VDegree()
        nu, nv = surf.NbUPoles(), surf.NbVPoles()
        P = np.empty((nu, nv, 3))
        for i in range(nu):
            for j in range(nv):
                p = surf.Pole(i + 1, j + 1)
                P[i, j] = (p.X(), p.Y(), p.Z())
        w = None
        if surf.IsURational() or surf.IsVRational():
            w = np.empty((nu, nv))
            for i in range(nu):
                for j in range(nv):
                    w[i, j] = surf.Weight(i + 1, j + 1)
        self.tu, self.tv = _arr(surf.UKnotSequence()), _arr(surf.VKnotSequence())
        self._set_net(P, w)

    @classmethod
    def from_surface(cls, surface, *, cache_grid=False, cache_pairs=False):
        """Read a surfacing.Surface directly, including without an OCCT copy."""
        obj = cls.__new__(cls)
        obj.bounds = obj.wrap = None
        obj.p, obj.q = surface.udeg, surface.vdeg
        obj.tu, obj.tv = surface.uknots, surface.vknots
        if surface.uperiodic or surface.vperiodic:
            obj.wrap = tuple((0., 1.) if flag else None for flag in (surface.uperiodic, surface.vperiodic))
        obj._set_net(*surface._expanded_net(), cache_grid=cache_grid, cache_pairs=cache_pairs)
        return obj

    def _set_net(self, P, w, *, cache_grid=False, cache_pairs=False):
        self._grid_rows = {} if cache_grid or cache_pairs else None
        self._cache_pairs = cache_pairs
        self._grid_bytes = 0
        self._failed_comb_grid = None
        nu, nv = P.shape[:2]
        # Differentiate in a local frame. A world offset times roundoff in
        # the basis derivatives can dominate the comb on an almost flat seam.
        # For rational patches translate before weighting and restore the
        # origin only after the entire quotient recurrence.
        self.origin = P[0, 0].copy()
        P = P - self.origin
        self.rational = w is not None
        self.A = np.concatenate([P * w[..., None], w[..., None]], axis=-1) if self.rational else P
        self.umin, self.umax = self.tu[self.p], self.tu[nu]
        self.vmin, self.vmax = self.tv[self.q], self.tv[nv]
        # At extrapolated parameters the local recurrence uses the
        # first or last span. Let SciPy handle degenerate end spans.
        self._end_spans = (self.umin < self.tu[self.p+1] and self.tu[nu-1] < self.umax
                           and self.vmin < self.tv[self.q+1] and self.tv[nv-1] < self.vmax)
        self._Bu = _identity_basis(self.tu, self.p, nu)
        self._Bv = _identity_basis(self.tv, self.q, nv)

    def _replace_polynomial_poles(self, poles):
        """Move a finite polynomial net in the same basis, including its local origin."""
        poles = np.ascontiguousarray(poles, float)
        if self.rational or poles.shape != self.A.shape or not np.isfinite(poles).all():
            raise ValueError("expected finite polynomial poles in the original layout")
        self.origin = poles[0, 0].copy()
        self.A = poles - self.origin

    def derivs(self, uv, left=None, *, grid=False, order=3):
        """Evaluate paired parameters or the row-major product of the two columns."""
        u, v = np.asarray(uv, float).T
        return self._derivs(u, v, left, grid, order)

    def grid_derivs(self, u, v, *, order=3):
        """Evaluate a rectangular grid with one basis evaluation per axis."""
        return self._derivs(u, v, None, True, order)

    def trimmed_derivs(self, u, v, inside):
        """Evaluate retained grid sites with the arithmetic of paired probes."""
        mask = np.asarray(inside, bool).reshape(len(u), len(v))
        count = np.count_nonzero(mask)
        if not self._local_pairs(count, 3):
            return self.derivs(_GridUV(u, v)[mask])
        return next(self._trimmed_blocks(u, v, mask, count, [slice(0, count)]))[1]

    def _trimmed_blocks(self, u, v, mask, count, blocks, *, packed=None):
        """Consecutive retained-site slices after selecting local support once."""
        u, v = self._parameters(u, v, None)
        degrees = None if (self.p, self.q) == _PANEL_DEGREES else (self.p, self.q)
        # Keep occupied V columns across blocks. Only the U contractions
        # for a row split between two blocks may need to be repeated.
        spans = np.full(len(v), -1, np.intp)
        V = np.zeros((len(v), 4, self.q+1))
        start = 0
        # Reflection needs just the nine XYZ derivatives in site order.
        # A rational quotient still needs the local position and weights.
        direct = not self.rational and packed == tuple(_DERIV[1:])
        for rows in blocks:
            size = min(rows.stop, count) - rows.start
            if direct:
                data = np.empty((size, len(packed), 3))
                values = data.swapaxes(0, 1)
            else:
                values = np.empty((len(_DERIV), size, self.A.shape[2]))
            start = _fill_trim_grid(self.A, self.tu, self.tv, u, v, mask, values, degrees,
                                    start, spans, V, int(direct))
            if not direct:
                d = self._euclidean(dict(zip(_DERIV, values)))
                data = d if packed is None else np.stack([d[key] for key in packed], axis=1)
            yield rows, data

    def _basis_rows(self, basis, t, order, limit):
        n = len(basis.c)
        # A trial changes poles, never the two identity-coefficient
        # splines. Count the shifted parameter bytes as well as the rows
        # against one shared limit for both axes and all sampling sites.
        size = t.nbytes * (1 + n * (order + 1))
        cache = self._grid_rows is not None and t.ndim == 1 and 0 < size <= limit
        if cache:
            key = basis, order, t.tobytes()
            if key in self._grid_rows:
                return self._grid_rows[key]
        # Both splines have identity coefficients. Find each span once
        # for all orders and leave columns outside its support at zero.
        rows = None
        if self._end_spans and t.ndim == 1 and hasattr(_fill_basis_rows, "py_func"):
            work = np.empty((order + 1, basis.k + 1))
            dense = np.zeros((order + 1, len(t), n))
            if _fill_basis_rows(basis.t, basis.k, t, work, dense):
                rows = list(dense)
        if rows is None:
            rows = [basis(t, a) if a <= basis.k else np.zeros((len(t), n)) for a in range(order + 1)]
        if cache and self._grid_bytes + size <= limit:
            self._grid_rows[key] = rows
            self._grid_bytes += size
        return rows

    def _tensor_basis(self, u, v, order, limit):
        nu, nv, c = self.A.shape
        Bu = self._basis_rows(self._Bu, u, order, limit)
        Bv = self._basis_rows(self._Bv, v, order, limit)
        return Bu, Bv, self.A.reshape(nu, nv * c)

    def _tensor_factors(self, u, v, order, limit):
        Bu, Bv, A2 = self._tensor_basis(u, v, order, limit)
        _, nv, c = self.A.shape
        X = [(B @ A2).reshape(len(u), nv, c) for B in Bu]
        return X, Bv

    def _parameters(self, u, v, left):
        """Use the side inside the trim, including at a periodic seam."""
        u, v = np.array(u, float), np.array(v, float)
        for k, (knots, lo, hi) in enumerate(((self.tu, self.umin, self.umax), (self.tv, self.vmin, self.vmax))):
            x = (u, v)[k]
            # scipy takes the right limit at interior knots. On an edge
            # follow the local trim into the face: at a notch its UV box
            # extends past the edge. For the face grid use the box ends.
            if left is not None:
                from_left = left[:, k]
            elif self.bounds is not None:
                from_left = x == self.bounds[2 * k + 1]
            else:
                from_left = False
            w = self.wrap[k] if self.wrap is not None else None
            if w is not None:
                degree = self.p if k == 0 else self.q
                _wrap_parameters(x, knots[degree:-degree], w[1])
                x[from_left & (x == lo)] = hi
            interior = from_left & (lo < x) & (x < hi)
            if interior.any():
                take = interior & np.isin(x, knots)
                x[take] = np.nextafter(x[take], -np.inf)
        return u, v

    def _local_pairs(self, count, order):
        from .surfacing import _BASIS_CACHE_MAX_ENTRY

        # Bu, Bv and the intermediate u contractions grow with every
        # probe and pole. Stay vectorized for small batches or without JIT.
        nu, nv, c = self.A.shape
        workspace = count * np.dtype(float).itemsize * (order + 1) * (nu + nv + nv*c)
        return (self._end_spans and workspace > _BASIS_CACHE_MAX_ENTRY
                and hasattr(_fill_paired, "py_func"))

    def _local_derivs(self, u, v, order, left=None):
        """Keep local spline arithmetic on a subset of an existing paired batch."""
        u, v = self._parameters(u, v, left)
        values = _paired_derivatives(self.A, self.tu, self.tv, u, v, order)
        return self._euclidean(dict(zip(_DERIV, values)))

    def _derivs(self, u, v, left, grid, order):
        # Distances need positions, reflections need first derivatives.
        # Curvature needs order two, curvature rates need order three.
        if order not in (0, 1, 2, 3):
            raise ValueError("derivative order must be 0 through 3")
        if not grid and self._local_pairs(u.size, order):
            return self._local_derivs(u, v, order, left)
        from .surfacing import _BASIS_CACHE_MAX_ENTRY

        keys = _DERIV[:(order + 1) * (order + 2) // 2]
        u, v = self._parameters(u, v, left)
        c = self.A.shape[2]
        limit = _BASIS_CACHE_MAX_ENTRY if grid or self._cache_pairs else 0
        X, Bv = self._tensor_factors(u, v, order, limit)
        if grid:
            raw = {(a, b): (Bv[b] @ X[a]).reshape(-1, c) for a, b in keys}
        elif (c == 3 and self._end_spans and u.ndim == v.ndim == 1 and len(u) == len(v)
              and hasattr(_paired_xyz, "py_func")):
            raw = {(a, b): _paired_xyz(Bv[b], X[a]) for a, b in keys}
        else:
            raw = {(a, b): np.einsum("kj,kjc->kc", Bv[b], X[a]) for a, b in keys}
        return self._euclidean(raw)

    def _euclidean(self, raw):
        """Undo weighting in increasing derivative order, then restore the origin."""
        if not self.rational:
            raw[0, 0] += self.origin
            return raw
        if len(raw) == len(_DERIV) and _jit_errors_ok():
            from .surfacing import _grid_quotient_kernel

            quotient = _grid_quotient_kernel()
            if quotient is not None:
                # The surface kernel takes channels first, V order varying
                # fastest. Keep contiguous XYZ for the comb kernels and
                # leave raw intact for NumPy diagnostics on overflow.
                keys = sorted(raw)
                out = {k: np.empty((len(row), 3)) for k, row in raw.items()}
                quotient(tuple(raw[k].T for k in keys), tuple(out[k].T for k in keys))
                if all(np.isfinite(row).all() for row in out.values()):
                    out[0, 0] += self.origin
                    return out
        from math import comb
        out = {}
        w = {k: raw[k][:, 3] for k in raw}
        for a, b in raw:
            num = raw[(a, b)][:, :3].copy()
            for i in range(a + 1):
                for j in range(b + 1):
                    if (i, j) != (0, 0):
                        num -= comb(a, i) * comb(b, j) * w[(i, j)][:, None] * out[(a - i, b - j)]
            out[(a, b)] = num / w[(0, 0)][:, None]
        out[0, 0] += self.origin
        return out


def _jit_errors_ok():
    """Keep NumPy's diagnostics for callers trapping floating point errors."""
    errors = np.geterr()
    return errors["under"] == "ignore" and set(errors.values()) <= {"warn", "ignore"}


class _AdaptorFace:
    """Other faces use OpenCascade's requested derivative order, sample by sample."""

    def __init__(self, face):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        self.ad = BRepAdaptor_Surface(face)
        self.umin, self.umax = self.ad.FirstUParameter(), self.ad.LastUParameter()
        self.vmin, self.vmax = self.ad.FirstVParameter(), self.ad.LastVParameter()

    def derivs(self, uv, *, order=3):
        from OCP.gp import gp_Pnt, gp_Vec
        if order not in (0, 1, 2, 3):
            raise ValueError("derivative order must be 0 through 3")
        evaluate = (self.ad.D0, self.ad.D1, self.ad.D2, self.ad.D3)[order]
        # OpenCascade places the pure derivatives before the mixed ones.
        keys = [(1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (3, 0), (0, 3), (2, 1), (1, 2)]
        keys = [(0, 0)] + [k for k in keys if sum(k) <= order]
        values = [gp_Pnt()] + [gp_Vec() for _ in keys[1:]]
        out = {k: np.empty((len(uv), 3)) for k in keys}
        for n in range(len(uv)):
            evaluate(float(uv[n, 0]), float(uv[n, 1]), *values)
            for k, vv in zip(keys, values):
                out[k][n] = (vv.X(), vv.Y(), vv.Z())
        return out


class _ElementaryFace:
    """Evaluate a native plane or cylinder in its actual STEP frame.

    Both have constant iso-curve curvatures. Do not infer these types
    from samples: the comb of an almost planar spline can still ripple.
    """

    def __init__(self, surface, radius):
        p = surface.Position()
        self.origin = np.array(p.Location().Coord())
        self.x, self.y, self.z = (np.array(d.Coord())
                                for d in (p.XDirection(), p.YDirection(), p.Direction()))
        self.radius = radius

    def derivs(self, uv, *, order=3):
        if order not in (0, 1, 2, 3):
            raise ValueError("derivative order must be 0 through 3")
        u, v = np.asarray(uv, float).T[:, :, None]
        out = {key: np.zeros((len(u), 3)) for key in _DERIV if sum(key) <= order}
        if self.radius is None:
            out[0, 0] = self.origin + u*self.x + v*self.y
            if order:
                out[1, 0][:], out[0, 1][:] = self.x, self.y
        else:
            c, s = self.radius*np.cos(u), self.radius*np.sin(u)
            radial = c*self.x + s*self.y
            out[0, 0] = self.origin + radial + v*self.z
            if order:
                out[1, 0], out[0, 1][:] = c*self.y - s*self.x, self.z
            if order >= 2:
                out[2, 0] = -radial
            if order >= 3:
                out[3, 0] = -out[1, 0]
        return out


def _face_eval(face):
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_BSplineSurface, Geom_Plane, Geom_CylindricalSurface
    s = BRep_Tool.Surface_s(face)
    if isinstance(s, Geom_Plane):
        return _ElementaryFace(s, None)
    if isinstance(s, Geom_CylindricalSurface):
        return _ElementaryFace(s, s.Radius())
    if isinstance(s, Geom_BSplineSurface):
        return _BSplineFace(s, BRepTools.UVBounds_s(face))
    return _AdaptorFace(face)


# ---- the local geometry at a point of a surface -----------------------------

def _dual_frame(D):
    """Reciprocal tangents for resolving a vector into (u, v) steps.

    On a skew patch the Gram determinant E G - F² can round to zero
    even when the Jacobian has full rank. Compute the area directly.
    """
    Su, Sv = D[(1, 0)], D[(0, 1)]
    area = np.cross(Su, Sv)
    reciprocal = area / np.maximum(_dot(area, area), 1e-300)[:, None]
    return np.cross(Sv, reciprocal), np.cross(reciprocal, Su)


def _H(D, a, b):
    return (D[(2, 0)] * (a[0] * b[0])[..., None] + D[(1, 1)] * (a[0] * b[1] + a[1] * b[0])[..., None]
            + D[(0, 2)] * (a[1] * b[1])[..., None])


def _T3(D, w):
    u, v = w
    return (D[(3, 0)] * (u ** 3)[..., None] + 3 * D[(2, 1)] * (u * u * v)[..., None]
            + 3 * D[(1, 2)] * (u * v * v)[..., None] + D[(0, 3)] * (v ** 3)[..., None])


def _dot(a, b):
    # Sum XYZ in order. A general contraction can round differently at
    # a grading threshold, and reducing thousands of short rows is costly.
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-300)


@njit(cache=True, inline="always")
def _dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(cache=True, inline="always")
def _cross3(a, b):
    return a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]


@njit(cache=True)
def _grid_unit_normals(du, dv, out):
    """Write a rectangular patch directly into a possibly strided XYZ grid."""
    k = 0
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            area = _cross3(du[k], dv[k])
            length = np.sqrt(_dot3(area, area))
            if not 0. < length < np.inf:
                return False  # Let NumPy diagnose the whole patch.
            for axis in range(3):
                out[i, j, axis] = area[axis] / length
            k += 1
    return True


@njit(cache=True, error_model="numpy")
def _section_frame(su, sv, normal, tangent):
    """Project one edge direction per site and resolve both section axes."""
    T, d = np.empty_like(tangent), np.empty_like(tangent)
    x, y, u, v = np.empty((4, len(T)))
    for i in range(len(T)):
        n, t = normal[i], tangent[i]
        s = _dot3(t, n)
        p = t[0]-s*n[0], t[1]-s*n[1], t[2]-s*n[2]
        length = max(np.sqrt(_dot3(p, p)), 1e-300)
        along = p[0]/length, p[1]/length, p[2]/length
        across = _cross3(n, along)
        T[i, 0], T[i, 1], T[i, 2] = along
        d[i, 0], d[i, 1], d[i, 2] = across
        # As in _dual_frame, use the unoriented area even on a reversed
        # face. A Gram determinant can vanish on a regular skew chart.
        area = _cross3(su[i], sv[i])
        g = max(_dot3(area, area), 1e-300)
        if not (np.isfinite(length) and np.isfinite(g)):
            return None
        r = area[0]/g, area[1]/g, area[2]/g
        du, dv = _cross3(sv[i], r), _cross3(r, su[i])
        x[i], y[i] = _dot3(du, along), _dot3(dv, along)
        u[i], v[i] = _dot3(du, across), _dot3(dv, across)
    # A single row in the direction sweep used by _section_projections.
    return T, d, (x[None], y[None]), (u[None], v[None])


@njit(cache=True)
def _section_projections(second, third, n, T, d, wT, wd, u3, v3, out):
    """Project the three Hessian terms and cubic along d in one XYZ pass."""
    uu, uv, vv = second
    uuu, uuv, uvv, vvv = third
    TT, Td, dd, k3 = out
    for j in range(len(T)):
        for i in range(len(n)):
            x, y = wT[0][j, i], wT[1][j, i]
            u, v = wd[0][j, i], wd[1][j, i]
            # Keep the products in _H and _T3 in order before projecting.
            # Start at negative zero to retain the sign of a first -0.
            tt = td = kdd = along = across = cubic = -0.
            for k in range(3):
                a, b, c = uu[i, k], uv[i, k], vv[i, k]
                normal = n[i, k]
                tt += (a*(x*x) + b*(x*y + y*x) + c*(y*y)) * normal
                td += (a*(x*u) + b*(x*v + y*u) + c*(y*v)) * normal
                h = a*(u*u) + b*(u*v + v*u) + c*(v*v)
                kdd += h * normal
                along += h * T[j, i, k]
                across += h * d[j, i, k]
                cubic += (uuu[i, k]*u3[j, i] + 3*uuv[i, k]*(u*u*v)
                          + 3*uvv[i, k]*(u*v*v) + vvv[i, k]*v3[j, i]) * normal
            TT[j, i], Td[j, i], dd[j, i] = tt, td, kdd
            k3[j, i] = 3.0 * (-along) * td + cubic - 3.0 * kdd * across


def _project_sections(D, n, T, d, wT, wd):
    second = D[2, 0], D[1, 1], D[0, 2]
    third = D[3, 0], D[2, 1], D[1, 2], D[0, 3]
    out = np.empty((4, *T.shape[:2]))
    # NumPy's powers can round differently from u*u*u.
    _section_projections(second, third, n, T, d, wT, wd, wd[0]**3, wd[1]**3, out)
    return out


def _section_terms(D, n, T, d, wT, wd):
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # Three _H calls and one _T3 form 3*3 + 4 scaled XYZ arrays.
    # Use the fused projection for dense sweeps exceeding the probe budget.
    if (T.ndim == 3 and T.shape[-1] == 3 and T.dtype == float
            and (3*3 + 4) * T.nbytes > _BASIS_CACHE_MAX_ENTRY
            and hasattr(_section_projections, "py_func")):
        if all(a.shape == T.shape[1:] and a.dtype == float
               for a in (n, *(D[key] for key in _DERIV[1:]))):
            return _project_sections(D, n, T, d, wT, wd)
    Hdd = _H(D, wd, wd)
    TT = _dot(_H(D, wT, wT), n)
    Td = _dot(_H(D, wT, wd), n)
    kdd = _dot(Hdd, n)
    beta = -_dot(Hdd, T)
    k3 = 3.0 * beta * Td + _dot(_T3(D, wd), n) - 3.0 * kdd * _dot(Hdd, d)
    return TT, Td, kdd, k3


def local(D, n, T):
    """The cross-section at a point: D the derivatives, n the unit normal
    (oriented), T the edge direction. A leading direction axis on T
    shares the same sites and reciprocal tangents across sections.
    Returns d = n x T, the shape operator
    in (T, d) {"TT", "Td", "dd"} and k3, the arclength derivative of the
    cross-section's curvature (module docstring)."""
    # Each side of a join has one direction per site. Keep broadcast
    # inputs, unusual error modes and exceptional arithmetic in NumPy.
    if (hasattr(_section_frame, "py_func") and isinstance(T, np.ndarray) and T.ndim == 2 and T.shape[1] == 3
            and np.geterr()["under"] == "ignore" and set(np.geterr().values()) <= {"warn", "ignore"}
            and all(type(a) is np.ndarray and a.shape == T.shape and a.dtype == float and a.flags.c_contiguous
                    for a in (T, n, *(D[key] for key in _DERIV[1:])))):
        frame = _section_frame(D[1, 0], D[0, 1], n, T)
        if frame is not None:
            t, d, wT, wd = frame
            terms = _project_sections(D, n, t[None], d[None], wT, wd)
            if np.isfinite(terms).all():
                TT, Td, kdd, k3 = terms[:, 0]
                return {"T": t, "d": d, "TT": TT, "Td": Td, "dd": kdd, "k3": k3}
    T = _unit(T - _dot(T, n)[..., None] * n)
    d = np.cross(n, T)
    du, dv = _dual_frame(D)
    wT, wd = (_dot(du, T), _dot(dv, T)), (_dot(du, d), _dot(dv, d))
    TT, Td, kdd, k3 = _section_terms(D, n, T, d, wT, wd)
    return {"T": T, "d": d, "TT": TT, "Td": Td, "dd": kdd, "k3": k3}


def _roots(a11, a12, a22, level=0.0):
    """Two angles with a11 cos² + a12 cos sin + a22 sin² = level
    (zero if absent) and the phase of the double-angle harmonic."""
    delta = a11 - a22
    Rr = 0.5 * np.sqrt(delta ** 2 + a12 ** 2)
    phi = np.arctan2(a12, delta)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (level - 0.5 * (a11 + a22)) / np.where(Rr > 0, Rr, 1.0)
    ok = (Rr > 0) & (np.abs(r) <= 1.0 + 1e-12)
    ac = np.arccos(np.clip(r, -1, 1))
    return np.where(ok, 0.5 * (phi + ac), 0.0), np.where(ok, 0.5 * (phi - ac), 0.0), phi


def _stripe_product(A, B):
    """Entries of A^T B for symmetric operators stored as TT, Td, dd."""
    if A.dtype == B.dtype == np.float64:
        a, b, c = A.T
        d, e, f = B.T
        # Accumulate from positive zero as in einsum. The sign of
        # zero can select a different direction in atan2.
        x = 0.0 + a*e + b*f
        y = x if A is B else 0.0 + b*d + c*e
        return 0.0 + a*d + b*e, x, y, 0.0 + b*e + c*f

    # Keep NumPy's accumulation precision for other inputs, in
    # particular half-precision products near the visibility cutoff.
    def mat(W):
        return np.ascontiguousarray(np.stack((W[:, :2], W[:, 1:]), axis=1))
    left = mat(A)
    m = np.einsum("kji,kjl->kil", left, left if A is B else mat(B))
    return m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1]


def _stripe_directions(WA, WB, vis2):
    """Candidate stripe directions from the packed shape operators."""
    def symmetric(tt, td, dt, dd):
        return 0.5 * (tt + tt), 0.5 * (td + dt), 0.5 * (dd + dd)

    # Symmetric parts of A^T R B (cross) and A^T B (dot). The quarter
    # turn R promotes the cross product to at least double precision.
    dtype = np.result_type(WA, WB, float)
    a, b, c = WA.astype(dtype, copy=False).T
    d, e, f = WB.astype(dtype, copy=False).T
    c11, c12, c22 = symmetric(0.0 + a*e - b*d, 0.0 + a*f - b*e,
                              0.0 + b*e - c*d, 0.0 + b*f - c*e)
    d11, d12, d22 = symmetric(*_stripe_product(WA, WB))
    # det[Sc gamma, Sd gamma]. Keep both mixed products even when
    # they cancel algebraically, to preserve the roots near a tie.
    a11 = c11*d12 - c12*d11
    a22 = c12*d22 - c22*d12
    a12 = (c11*d22 + c12*d12) - (c12*d12 + c22*d11)

    # Solve the stationary, cross-zero and two visibility equations
    # together. The phase of |W gamma|^2 also gives its principal axes.
    def visibility(W):
        tt, td, _, dd = _stripe_product(W, W)
        return tt, 2.0*td, dd

    forms = [(a11, a12, a22), (c11, 2.0*c12, c22), visibility(WA), visibility(WB)]
    if WA.dtype == WB.dtype == np.float64:
        level = np.empty((len(forms), len(WA)))
        level[:2] = 0.0
        level[2:] = vis2
        xx, xy, yy = map(np.asarray, zip(*forms))
        roots = zip(*_roots(xx, xy, yy, level))
    else:
        # Stacking would promote lower precision visibility equations
        # before evaluating their radii and phases.
        roots = (_roots(*form, level) for form, level in zip(forms, (0., 0., vis2, vis2)))

    (p, q, _), (cross1, cross2, _), left, right = roots
    cand = [p, p + np.pi / 2, q, q + np.pi / 2, cross1, cross2]
    for first, second, phase in (left, right):
        top = 0.5 * phase
        cand += [first, second, top, top + np.pi / 2]
    return cand


def _stripe_gradient_bound(W):
    """Bound |W gamma| for every direction in the stripe search."""
    # Each sine and cosine has magnitude at most one. Bound the two
    # components separately, then round their length as in _stripe_angles.
    tt, td, dd = np.abs(W).T
    x, y = tt + td, td + dd
    return np.sqrt(x*x + y*y)


def _stripe_angles(WA, WB, vis, c, s):
    """Maximum visible angle per site, with directions down the rows."""
    def gradient(W):
        tt, td, dd = W.T
        return tt*c + td*s, td*c + dd*s

    x, y = gradient(WA)
    u, v = gradient(WB)
    shown = (np.sqrt(x*x + y*y) >= vis) & (np.sqrt(u*u + v*v) >= vis)
    # As in sum(axis=1), start the dot product at positive zero. A
    # vanished gradient must not turn atan2(0, -0) into a 180° kink.
    dot = 0.0 + x*u + y*v
    angle = np.arctan2(np.abs(x*v - y*u), dot)
    return np.max(np.where(shown, angle, 0.0), axis=0)


def stripe_kink(WA, WB, visible=0.0):
    """Worst angle (degrees) between the stripe directions on the two sides
    of an edge over every gradient gamma of the stripe function, given the
    shape operators WA, WB (each (K, 3): TT, Td, dd) in the frame (T, d).

    G = -W gamma, so the kink is the angle between WA gamma and WB gamma;
    tan = cross / dot, both quadratic in gamma (|gamma| = 1: the fastest a
    stripe function turns). The angle is stationary where
    det[Sc gamma, Sd gamma] = 0 (Sc, Sd the symmetric matrices of cross and
    dot), a quadratic form, so at most two directions; a 180 degree kink is
    a cusp of |cross| (cross = 0 with dot < 0), also a quadratic form.
    `visible`: the smallest |G| that shows a stripe (one stripe pitch over
    the part's size): where a side's gradient is under it the stripe is
    too far from the next to be seen, so only directions whose gradients
    reach it count, the boundary of that set (|W gamma| = visible, a root of
    a quadratic in cos 2 psi) is also tried. (A stripe that is there on one
    side only is not a kink but a stripe that ends: `stripeJump`.)"""
    from .surfacing import _probe_block_size, _probe_blocks

    # Check before slicing so a trailing row on one side cannot be lost.
    if WA.shape != WB.shape or WA.ndim != 2 or WA.shape[1] != 3:
        raise ValueError("Expected matching (K, 3) shape operators at a seam")
    # NaN gradients would otherwise fail both visibility tests and report
    # a perfect zero kink.
    if not (np.isfinite(WA).all() and np.isfinite(WB).all() and np.isfinite(visible).all()):
        raise ValueError("Non-finite shape operator or stripe visibility at a seam")
    K = len(WA)
    vis = np.broadcast_to(np.asarray(visible, float), (K,))
    # The 16 fixed directions include both axes and both diagonals.
    # Broadcast their unit vectors across all sites. Evaluate roots in
    # their native dtype so stacking cannot change sin/cos near a cutoff.
    fixed = np.linspace(0.0, np.pi, 16, endpoint=False)[:, None]
    c, s = np.cos(fixed), np.sin(fixed)
    # Bound the direction-by-site scratch (angles, cos/sin, four gradient
    # components, dot and cross products and arithmetic temporaries).
    best = np.empty(K, dtype=np.result_type(WA, WB, float))
    # The 16 fixed directions outnumber the 14 roots and extrema.
    block = _probe_block_size(12 * len(fixed) * best.itemsize)
    errors = np.geterr()
    can_bound = (WA.dtype == WB.dtype == np.float64 and errors["under"] == "ignore"
                 and set(errors.values()) <= {"warn", "ignore"})
    for rows in _probe_blocks(K, block):
        a, b = WA[rows], WB[rows]
        threshold = vis[rows] * (1.0 - 1e-9)
        if can_bound:
            # Either side can rule out a kink at each site. Leave mixed
            # blocks intact so near-ties see the same vector arithmetic.
            with np.errstate(over="ignore"):
                hidden = (_stripe_gradient_bound(a) < threshold) | (_stripe_gradient_bound(b) < threshold)
            if hidden.all():
                best[rows] = 0.0
                continue
        peak = _stripe_angles(a, b, threshold, c, s)
        groups = {}
        for psi in _stripe_directions(a, b, vis[rows]**2):
            groups.setdefault(psi.dtype, []).append(psi)
        for group in groups.values():
            psi = np.stack(group)
            peak = np.maximum(peak, _stripe_angles(a, b, threshold, np.cos(psi), np.sin(psi)))
        best[rows] = peak
    return np.degrees(best)


# ---- topology ---------------------------------------------------------------

def _topology(shape, *, rims=None, seams=False):
    """faces (list), and per interior edge: (edge index as edge_continuity
    numbers it, edge, face a, face b, face indices)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape

    from .surfacing import _edge_face_map
    from .surfacequality import _as_face
    shape = _as_face(shape)
    fm = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fm)
    faces = [TopoDS.Face(fm.FindKey(i)) for i in range(1, fm.Extent() + 1)]
    m = _edge_face_map()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    edges, openEdges = [], 0
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge(m.FindKey(i))
        # OCC's Python list iterator is costly even for the usual
        # two ancestors. Preserve their order and deduplicate seams;
        # retain a full walk for repeated and non-manifold uses.
        uses = m.FindFromIndex(i)
        if uses.Size() == 2:
            a, b = fm.FindIndex(uses.First()), fm.FindIndex(uses.Last())
            ids = [a] if a == b else [a, b]
        elif uses.Size() == 1:
            ids = [fm.FindIndex(uses.First())]
        else:
            ids = list(dict.fromkeys(fm.FindIndex(f) for f in uses))
        if len(ids) == 1:
            # A closed face can meet itself with only positional
            # continuity. Keep this edge out of the free rims and the
            # two-face editing graph, but grade the join on request.
            f = faces[ids[0] - 1]
            if BRep_Tool.Degenerated_s(e):
                continue
            if BRep_Tool.IsClosed_s(e, f):
                if seams:
                    edges.append((i, e, f, f, (ids[0] - 1,) * 2))
            else:
                openEdges += 1
                if rims is not None:
                    rims.setdefault(ids[0] - 1, []).append(e)
            continue
        if len(ids) != 2:
            continue
        fa, fb = faces[ids[0] - 1], faces[ids[1] - 1]
        if BRep_Tool.IsClosed_s(e, fa):
            continue                    # a seam
        edges.append((i, e, fa, fb, (ids[0] - 1, ids[1] - 1)))
    return faces, edges, openEdges


def _pcurve_samples(e, f, t):
    """uv (K, 2) and d uv / dt (K, 2) of edge e on face f at edge parameters t."""
    from OCP.BRep import BRep_Tool
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Pnt2d, gp_Vec2d
    c2 = BRep_Tool.CurveOnSurface_s(e, f, 0.0, 0.0)
    if isinstance(c2, Geom2d_Line):
        o, dr = c2.Location(), c2.Direction()
        return (np.array([o.X(), o.Y()]) + np.outer(t, [dr.X(), dr.Y()]), np.tile([dr.X(), dr.Y()], (len(t), 1)))
    p, v = gp_Pnt2d(), gp_Vec2d()
    uv, duv = np.empty((len(t), 2)), np.empty((len(t), 2))
    for k, tt in enumerate(t):
        c2.D1(float(tt), p, v)
        uv[k] = (p.X(), p.Y())
        duv[k] = (v.X(), v.Y())
    return uv, duv


def edge_samples(shape, samples=12, faces_cache=None):
    """Everything the checks need at `samples` points inside every shared
    edge, as flat arrays (one row per sample) with per-edge bookkeeping."""
    return _edge_samples(_topology(shape), samples, {})


def _periodic_knots(inner, wrap, lo, hi):
    """Repeat the seam and the interior knots in each period the trim visits."""
    from math import floor

    origin, period = wrap
    first, last = floor((lo-origin)/period), floor((hi-origin)/period)
    shifts = np.arange(first, last+1) * period
    return (np.r_[origin, inner] + shifts[:, None]).ravel()


def _line_crossings(c, start, end, uknots, vknots, wrap):
    """Solve knot crossings directly in the parameter of a straight UV line."""
    cuts = []
    o, d = c.Location(), c.Direction()
    for axis, (knots, x, dx) in enumerate(((uknots, o.X(), d.X()), (vknots, o.Y(), d.Y()))):
        if not dx:
            continue
        if wrap is not None and wrap[axis] is not None:
            lo, hi = sorted((x + start*dx, x + end*dx))
            knots = _periodic_knots(knots, wrap[axis], lo, hi)
            # A trim endpoint can round inside when solving for t.
            knots = knots[(lo < knots) & (knots < hi)]
        if len(knots):
            t = (knots - x) / dx
            cuts.extend(t[(start < t) & (t < end)])
    return cuts


def _periodic_crossings(knots, wrap, seed, intersect):
    """Visit each period reached by a continuous trace, including its seams."""
    from math import floor

    origin, period = wrap
    start = floor((seed - origin) / period)

    # A trace can turn back across a seam before its other endpoint.
    # To reach any farther copy it must meet the intervening seam.
    def outside(i, step):
        seam = origin + i * period
        while intersect(seam):
            i += step
            following = origin + i * period
            if following == seam:
                raise ValueError("Cannot resolve adjacent pcurve periods")
            seam = following
        return i

    for i in range(outside(start, -1), outside(start + 1, 1)):
        for knot in knots:
            intersect(knot + i * period)


def _pcurve_crossings(c, start, end, uknots, vknots, wrap=None):
    """Intersect the trimmed UV trace with knot lines in edge parameters."""
    from OCP.Geom2d import Geom2d_Line
    from OCP.Geom2dAdaptor import Geom2dAdaptor_Curve
    from OCP.Geom2dInt import Geom2dInt_GInter
    from OCP.IntRes2d import IntRes2d_Position
    from OCP.Precision import Precision
    from OCP.gp import gp_Dir2d, gp_Pnt2d

    trace = Geom2dAdaptor_Curve(c, start, end)
    cuts = []

    def add(point):
        # An overlap end at a trim limit can round just inside the
        # domain. The solver classifies it on the trimmed curve.
        if point.TransitionOfFirst().PositionOnCurve() == IntRes2d_Position.IntRes2d_Middle:
            t = point.ParamOnFirst()
            if start < t < end:
                cuts.append(t)

    for axis, knots in enumerate((uknots, vknots)):
        direction = gp_Dir2d(axis, 1-axis)

        def intersect(knot):
            origin = gp_Pnt2d(knot, 0.) if axis == 0 else gp_Pnt2d(0., knot)
            line = Geom2dAdaptor_Curve(Geom2d_Line(origin, direction))
            hits = Geom2dInt_GInter(trace, line, Precision.PConfusion_s(), Precision.PIntersection_s())
            if not hits.IsDone():
                raise ValueError(f"Could not intersect edge pcurve with {'UV'[axis]} knot {knot}")
            # A trim can cross the same knot several times or follow
            # it for part of the edge. Only the ends of an overlap cut it.
            for i in range(1, hits.NbPoints() + 1):
                add(hits.Point(i))
            for i in range(1, hits.NbSegments() + 1):
                segment = hits.Segment(i)
                if segment.HasFirstPoint():
                    add(segment.FirstPoint())
                if segment.HasLastPoint():
                    add(segment.LastPoint())
            # Even an endpoint contact counts when finding the range
            # of periods, though it does not add a probe.
            return hits.NbPoints() or hits.NbSegments()

        if wrap is not None and wrap[axis] is not None:
            seed = c.Value((start + end) / 2).Coord(axis + 1)
            _periodic_crossings(np.unique(knots), wrap[axis], seed, intersect)
        else:
            for knot in np.unique(knots):
                intersect(knot)
    return cuts


def _span_bounds(e, f, ev):
    """Original span boundaries and additional cuts on curved or periodic faces."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.Geom2d import Geom2d_Line
    from OCP.GeomAbs import GeomAbs_CN
    from OCP.OCP.collections import Array1_double

    # Even a CN interval request can skip C4 knots on a quintic surface.
    c = BRep_Tool.CurveOnSurface_s(e, f, 0., 0.)
    u, v = ev.tu[ev.p+1:-ev.p-1], ev.tv[ev.q+1:-ev.q-1]
    if isinstance(c, Geom2d_Line) and ev.wrap is None:
        start, end = BRep_Tool.Range_s(e)
        cuts = [start, end, *_line_crossings(c, start, end, u, v, ev.wrap)]
        return (np.unique(cuts) if len(cuts) > 2 else np.asarray(cuts)), []

    # A straight 3D edge can have a nonlinear pcurve. Keep the adaptor's
    # intervals for curved traces and pcurves shifted by a surface period.
    curve = BRepAdaptor_Curve(e, f)
    cuts = Array1_double(1, curve.NbIntervals(GeomAbs_CN) + 1)
    curve.Intervals(cuts, GeomAbs_CN)
    bounds = _arr(cuts)
    extra = []
    if isinstance(c, Geom2d_Line):
        extra = _line_crossings(c, bounds[0], bounds[-1], u, v, ev.wrap)
    elif len(u) or len(v) or ev.wrap is not None:
        extra = _pcurve_crossings(c, bounds[0], bounds[-1], u, v, ev.wrap)
    return bounds, extra


@cache
def _span_rule(degree):
    # At least degree + 1 interior sites, rounding up to keep the midpoint.
    sites = degree + 1 + degree % 2
    return sites, np.sin(np.pi / (4 * sites))**2


@njit(cache=True)
def _clamp_rows(local, p, x, rows, slope):
    """Form the right diagonal of de Boor's triangle in place."""
    for n in range(p, 0, -1):
        # Read row i+1 before replacing it. Row n is already final.
        for i in range(n):
            lo, hi = local[p+1-n+i], local[p+1+i]
            left, right = (hi-x)/(hi-lo), (x-lo)/(hi-lo)
            for j in range(p+1):
                u, v = rows[i, j], rows[i+1, j]
                if n == 1 and len(slope):
                    slope[j] = (v-u) * (p / abs(hi-lo))
                rows[i, j] = left*u + right*v


def _spline_row_jit():
    return hasattr(_clamp_rows, "py_func") and _jit_errors_ok()


def _trim_basis(t, p, x, reverse, *, with_slope=False):
    """Clamp at an interior cut, optionally returning the inward derivative row."""
    # Take the span pointing into the trim, also at a repeated knot.
    span = np.searchsorted(t, x, side="left" if reverse else "right") - 1
    active = slice(span-p, span+1)
    local = t[span-p:span+p+2]
    rows = np.eye(p+1)
    if reverse:
        local, rows = local[::-1], rows[::-1]
    if 0 < p and len(local) == 2*p+2 and _spline_row_jit():
        slope = np.empty(p+1 if with_slope else 0)
        _clamp_rows(local, p, x, rows, slope)
        return (active, rows, slope) if with_slope else (active, rows)
    # The right diagonal of de Boor's triangle is the control polygon
    # after clamping at x. Every denominator spans the chosen interval.
    slope = None
    for n in range(p, 0, -1):
        lo, hi = local[p+1-n:p+1], local[p+1:p+1+n]
        if with_slope and n == 1:
            # The last two de Boor points span the whole knot interval.
            # After clamping, the remaining span can be just one ulp.
            slope = (rows[1] - rows[0]) * (p / abs(hi[0] - lo[0]))
        # Compute each coefficient directly so a tiny contribution
        # from a large weight survives next to a knot.
        left, right = (hi-x)/(hi-lo), (x-lo)/(hi-lo)
        rows[:n] = left[:, None]*rows[:n] + right[:, None]*rows[1:n+1]
    return (active, rows, slope) if with_slope else (active, rows)


@njit(cache=True, inline="always")
def _contract_weights(first, degree, weights, work):
    """Contract the two active basis rows in the same order as a scalar spline."""
    value = slope = 0.
    for j in range(degree + 1):
        w = weights[first+j]
        value += work[0, j] * w
        slope += work[1, j] * w
    return value, slope


@njit(cache=True, error_model="numpy")
def _weight_value_slope(knots, degree, weights, x, work):
    first = _span_derivatives(knots, degree, x, work)
    return _contract_weights(first, degree, weights, work)


@njit(cache=True, error_model="numpy")
def _mixed_log_slope(knots, degree, inward, boundary, x, work):
    """Evaluate the log derivative of W²/A with a single basis calculation."""
    first = _span_derivatives(knots, degree, x, work)
    w, dw = _contract_weights(first, degree, inward, work)
    a, da = _contract_weights(first, degree, boundary, work)
    return 2*dw/w - da/a


def _rational_weight_modes(knots, degree, weights, start, end, memo=None, *, inward=None):
    """Candidate peaks of boundary position or transverse curvature on a retained piece."""
    lo, hi = sorted((start, end))
    first = np.searchsorted(knots, lo, side="right") - degree - 1
    last = np.searchsorted(knots, hi, side="left")
    active = weights[first:last]
    local = knots[first:last+degree+1]
    constant = np.all(active[1:] == active[:-1])
    roots = ()
    if not constant:
        # The end-weight formula covers a geometric boundary progression
        # only on a Bezier span. It says nothing about transverse speed.
        geometric = (len(active) == degree + 1 and knots[first+1] == knots[first+degree]
                     and knots[last] == knots[last+degree-1]
                     and np.all(active[1:] / active[:-1] == active[1] / active[0]))
        if not geometric:
            roots = _weight_roots(local, degree, active, start, end, memo)
    if inward is None:
        return roots
    inner = inward[first:last]
    if constant:
        if np.all(inner[1:] == inner[:-1]):
            return roots
    elif np.array_equal(inner / inner.max(), active / active.max()):
        # Proportional rows have the same peaks as the boundary.
        return roots
    return roots + _weight_roots(local, degree, inner, start, end, memo,
                                 squared=True, boundary=None if constant else active)


def _weight_roots(knots, degree, active, start, end, memo, *, squared=False, boundary=None):
    """Stationary sites for a single Bernstein factor on the directed trim."""
    # Adjacent faces often share the boundary but have different inward
    # rows. Cache each root family with just the functions it depends on.
    if memo is not None:
        key = (degree, start, end, squared, knots.tobytes(), active.tobytes(),
               None if boundary is None else boundary.tobytes())
        if key in memo:
            return memo[key]

    from scipy.interpolate import BSpline
    from scipy.optimize import brentq

    # For a Bezier denominator W, stationarity of B_i^p(s)/W(s)
    # gives p*s + s*(1-s)*W'(s)/W(s) = i. The left side is the
    # weighted mean control index. Its derivative in log(s/(1-s))
    # is the index variance, positive for positive weights. Evaluate
    # W on the spline so inserting knots preserves the root.
    #
    # With boundary sum A and inward sum W, transverse speed can
    # scale as W/A. A normal edit two rows in then contributes
    # B_i^p * A/W² to curvature. Use the log derivative of W²/A.
    # For constant A and affine W the peak is unique. General
    # profiles can have other extrema, so these are probes only.
    W = BSpline.construct_fast(knots, np.ascontiguousarray(active), degree)
    if boundary is not None:
        A = BSpline.construct_fast(knots, np.ascontiguousarray(boundary), degree)
    width = end - start
    # Every root search uses the same spline. Share the span search and
    # degree p-1 basis between W and W' at each trial parameter.
    work = np.empty((2, degree+1)) if hasattr(_weight_value_slope, "py_func") else None

    def residual(s, i):
        if s == 0. or s == 1.:
            return degree*s - i
        x = start + width*s
        if boundary is not None:
            if work is None:
                rate = 2*float(W(x, 1))/float(W(x)) - float(A(x, 1))/float(A(x))
            else:
                rate = _mixed_log_slope(W.t, degree, W.c, A.c, x, work)
            return degree*s - i + s*(1-s)*width*rate
        if work is None:
            value, slope = float(W(x)), float(W(x, 1))
        else:
            value, slope = _weight_value_slope(W.t, degree, W.c, x, work)
        if squared:
            slope *= 2
        return degree*s - i + s*(1-s)*width*slope/value

    roots = tuple(brentq(residual, 0., 1., args=(i,), xtol=np.finfo(float).eps)
                  for i in range(1, degree))
    if memo is not None:
        memo[key] = roots
    return roots


def _polynomial_speed_probe(poles, degree, a, b, cut=None):
    """Probe a first interior Bernstein peak compressed towards a slow corner."""
    from math import hypot, sqrt

    # At a clamped corner, remove shear along the join. The factor
    # converting the inward pole step to a derivative cancels in the ratio.
    def speed(rows):
        if cut is None:
            x, y, z = rows[1, 0] - rows[0, 0]
            u, v, w = rows[0, 1] - rows[0, 0]
        else:
            # Differentiate on the retained side of the cut, even at a
            # repeated knot. Subtract the local origin before contracting.
            basis, slope = cut
            x, y, z = basis @ (rows[1] - rows[0])
            u, v, w = slope @ (rows[0] - rows[0, 0])
        length = hypot(x, y, z)
        return hypot(y*w-z*v, z*u-x*w, x*v-y*u) / length if length else 0.

    slow, fast = speed(poles), speed(poles[::-1])
    if fast < slow:
        slow, fast, a, b = fast, slow, b, a
    if not 0 < slow < fast:
        return
    # With affine speed h(s)=lo+d*s, a normal edit two rows in
    # contributes s*(1-s)^(p-1)/h(s)^2. Its maximum solves
    # (p-2)*d*s² + (p*lo+d)*s - lo = 0. Scale by the fast end.
    lo = slow / fast
    d = 1. - lo
    t = degree*lo + d
    s = 2*lo / (t + hypot(t, 2*sqrt((degree-2)*d*lo)))
    # Supplement the end gap before the first degree-based span site.
    if s < 1 / (_span_rule(degree)[0] + 1):
        yield a + (b-a)*s


@njit(cache=True, error_model="numpy")
def _transverse_rate(trace, inward):
    """Return squared transverse speed and half its derivative along the trace."""
    if trace.shape[1] == 4:
        # Differentiate the quotient at the trace, including the
        # weight terms in both the second and mixed derivatives.
        P, U, UU = trace[0], trace[1], trace[2]
        H, dH = inward[0], inward[1]
        w = P[3]
        point = P[:3] / w
        T = (U[:3] - point*U[3]) / w
        dT = (UU[:3] - point*UU[3] - 2*T*U[3]) / w
        D = (H[:3] - point*H[3]) / w
        dD = (dH[:3] - point*dH[3] - T*H[3] - D*U[3]) / w
    else:
        T, dT = trace[0], trace[1]
        D, dD = inward[0], inward[1]
    # Project away shear along the tangent T. For V = D - k T,
    # V is perpendicular to T, so k' drops out of (|V|²)' / 2.
    tt = T @ T
    if not tt:
        return 0., 0.
    k = (D @ T) / tt
    V = D - k*T
    return V @ V, V @ (dD - k*dT)


def _speed_minima(t, degree, poles, cut):
    """Probe dips in transverse speed on one clamped spline piece."""
    from math import sqrt
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq

    rational = poles.shape[-1] == 4
    if rational and cut is None:
        # The quotient derivative annihilates the boundary row. Keep
        # just the neighbour so a much smaller weight survives.
        trace, inward = poles[:, 0], poles[:, 1]
    elif cut is None:
        trace = poles[:, 0] - poles[0, 0]
        inward = poles[:, 1] - poles[:, 0]
    else:
        basis, slope = cut
        trace = basis @ (poles if rational else poles - poles[0, 0])
        inward = slope @ (poles - poles[:, :1])
    work = np.empty((3, degree+1))
    # Preserve the original matrix products at every root trial. Only
    # rational traces need the value row for the quotient derivative.
    along = work if rational else work[1:]
    across = work[:2]
    project = getattr(_transverse_rate, "py_func", _transverse_rate)

    def rate(u):
        first = _span_derivatives(t, degree, u, work)
        active = slice(first, first+degree+1)
        return project(along @ trace[active], across @ inward[active])

    a, b = t[degree], t[-degree-1]
    h2, dh = rate(a)
    g2, dg = rate(b)
    # A tangent to |V| from either end reaching zero inside the piece
    # suggests a deep dip. An intervening maximum can give both ends
    # the same slope sign. A shallow dip can still be missed.
    if not ((dh < 0 and h2 + (b-a)*dh <= 0) or (dg > 0 and g2 - (b-a)*dg <= 0)):
        return

    # Defer compilation until a piece needs more than the end checks.
    if _spline_row_jit():
        project = _transverse_rate

    def slope_at(s):
        return rate((1-s)*a + s*b)[1]

    # Keep the whole-piece probe when bracketed. It can land on
    # just one dip, or even on the maximum between two dips. Always
    # check the degree-based sites for local brackets.
    tol = np.finfo(float).eps
    roots = []
    if dh < 0 < dg:
        s = brentq(slope_at, 0., 1., xtol=tol)
        roots.append(s)
        yield (1-s)*a + s*b
    sites, _ = _span_rule(degree)

    def minima(samples):
        left, prev = samples[0]
        for right, slope in samples[1:]:
            if prev < 0 <= slope and not any(left <= r <= right for r in roots):
                root = brentq(slope_at, left, right, xtol=tol)
                roots.append(root)
                yield (1-root)*a + root*b
            left, prev = right, slope

    grid = [i / (sites+1) for i in range(sites+2)]
    rates = [(h2, dh)] + [rate((1-x)*a + x*b) for x in grid[1:-1]] + [(g2, dg)]
    samples = [(x, d) for x, (_, d) in zip(grid, rates)]
    yield from minima(samples)

    # Two turns of the slope can fit between grid points. For quartic
    # speed, (|V|)' is cubic even though (|V|²)' has degree seven.
    # Use the interpolant only to suggest splits. Bracket and solve
    # on the original surface, retaining every earlier root.
    slopes = [d / sqrt(v) if v else 0. for v, d in rates]
    if not np.isfinite(slopes).all():
        return
    turns = CubicSpline(grid, slopes).derivative().roots(extrapolate=False)
    extra = [(x, slope_at(x)) for x in turns if 0 < x < 1]
    if extra:
        yield from minima(sorted(samples + extra))


def _shared_rows(t, degree):
    """Indices of the single control row shared across each p-fold knot."""
    interior = t[degree+1:-degree-1]
    if len(interior) < degree:
        return ()
    # The last copy, counting interior knots from one, indexes the
    # shared row. Lower multiplicities do not split the speed profile.
    return np.flatnonzero(interior[degree-1:] == interior[:1-degree]) + degree


def _bend_probes(bend, degree, a, b):
    """Probe a rapidly decaying transverse second derivative at a Bézier end."""
    # Up to a common factor, bend holds the Bernstein coefficients of
    # D = S_vv along the join. A third-row end edit contributes (1-u)^p
    # or u^p without touching the boundary or its tangent plane.
    p = len(bend) - 1
    for d, neighbour, start, stop in ((bend[0], bend[1], a, b), (bend[-1], bend[-2], b, a)):
        # The inward derivative is p (neighbour - d). If the tangent
        # to |D| reaches zero inside the span, use the same inset as
        # on a split join. Only the measured geometry sets the grade.
        if d @ (d + p*(neighbour - d)) < 0:
            sites, root = _span_rule(degree)
            yield start + (stop - start) * (root / (sites + 1))


def _side_probes(edge, face, ev, bounds, weight_modes):
    """Probe compressed ends and interior peaks on affine isoparametric joins."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.Geom2d import Geom2d_Line, Geom2d_BSplineCurve
    from OCP.TopAbs import TopAbs_REVERSED

    c = BRep_Tool.CurveOnSurface_s(edge, face, 0., 0.)
    if isinstance(c, Geom2d_BSplineCurve):
        if c.Degree() != 1 or c.NbPoles() != 2 or c.IsPeriodic() or c.IsRational():
            return
    elif not isinstance(c, Geom2d_Line):
        return
    knots = ev.tu, ev.tv
    degrees = ev.p, ev.q
    for t, p in zip(knots, degrees):
        if t[0] != t[p] or t[-1] != t[-p-1]:
            return

    def clamped_ends(uv):
        # A STEP pcurve can miss the corner by roundoff. Use the UV
        # classifier tolerance only to request extra probes. They still
        # follow the original trace. Require exact ends on tiny spans.
        ends = []
        for x, t, p in zip(uv, knots, degrees):
            if x == t[0] or (t[p+1]-t[0] > 2*_UV_TOL and abs(x-t[0]) <= _UV_TOL):
                ends.append(0)
            elif x == t[-1] or (t[-1]-t[-p-2] > 2*_UV_TOL and abs(x-t[-1]) <= _UV_TOL):
                ends.append(-1)
            else:
                ends.append(None)
        return ends

    first, last = c.Value(bounds[0]).Coord(), c.Value(bounds[-1]).Coord()
    if isinstance(c, Geom2d_BSplineCurve):
        # Evaluating a two-pole line at a STEP trim can round a
        # constant coordinate by one ulp. Keep the varying coordinate
        # from the actual edge interval, which may end inside the line.
        p0, p1 = c.Pole(1).Coord(), c.Pole(2).Coord()
        first, last = list(first), list(last)
        for i in (0, 1):
            if p0[i] == p1[i]:
                first[i] = last[i] = p0[i]
    start, end = clamped_ends(first), clamped_ends(last)
    fixed = [i for i in (0, 1) if first[i] == last[i]]
    if not fixed:
        fixed = [i for i in (0, 1) if start[i] is not None and start[i] == end[i]]
    if len(fixed) != 1:
        return
    cross, = fixed
    axis = 1-cross
    t, degree = knots[axis], degrees[axis]
    backward = last[axis] < first[axis]
    if not ev.rational and (degree < 2 or degrees[cross] < 2):
        return
    for uv, side in ((first, start), (last, end)):
        if side[axis] is None and not t[0] < uv[axis] < t[-1]:
            return
    rows = ev.A.swapaxes(0, axis)
    blend = cut = None
    if start[cross] is None:
        # An interior trim needs both the cut row and its inward neighbour.
        # As in _edge_samples, a forward wire keeps the face on its left.
        x, knots_cross = first[cross], knots[cross]
        if not knots_cross[0] < x < knots_cross[-1]:
            return
        rev = BRepTools.OriEdgeInFace_s(edge, face) == TopAbs_REVERSED
        decreasing = backward ^ (axis == 1) ^ rev
        idx, basis, slope = _trim_basis(knots_cross, degrees[cross], x, decreasing,
                                        with_slope=True)
        cut = basis[0], slope
        if ev.rational:
            blend = basis
        rows = rows[:, idx]
    elif start[cross] != 0:
        rows = rows[:, ::-1]

    # Only the direction along the join needs to be a single Bézier
    # span. Split and high-degree joins already get both end probes.
    if (not ev.rational and len(bounds) == 2 and max(degrees) < max(_PANEL_DEGREES)
            and len(rows) == degree+1):
        q = degrees[cross]
        if cut is None:
            # Scale the second pole step by the ratio of the first
            # two derivative knot widths (one on a Bézier patch).
            v = knots[cross] if start[cross] == 0 else knots[cross][::-1]
            ratio = (v[q+1] - v[0]) / (v[q+2] - v[0])
            bend = ratio * (rows[:, 2] - rows[:, 1]) - (rows[:, 1] - rows[:, 0])
        else:
            # Keep only the span selected by _trim_basis. At a knot
            # the opposite side can have a different second derivative.
            local = knots_cross[idx.start:idx.stop+q+1]
            basis2 = np.empty((3, q+1))
            _span_derivatives(local, q, x, basis2)
            bend = basis2[2] @ (rows - rows[:, :1])
        yield from _bend_probes(bend[::-1] if backward else bend, max(degrees), *bounds)
    if cut is None:
        rows = rows[:, :2]
    a, b = bounds[0], bounds[-1]
    if not ev.rational:
        # Trimming changes the edge interval but leaves the polynomial
        # and its peak in the original knot coordinates. Map only peaks
        # on the retained trace, including when the edge runs backwards.
        if {start[axis], end[axis]} == {0, -1}:
            yield from _polynomial_speed_probe(rows[::-1] if backward else rows, degree, a, b, cut)
        else:
            for u in _polynomial_speed_probe(rows, degree, t[0], t[-1], cut):
                fraction = (u-first[axis]) / (last[axis]-first[axis])
                if 0 < fraction < 1:
                    yield a + (b-a)*fraction
    cuts = _shared_rows(t, degree)
    if degree >= 2 and degrees[cross] >= 2:
        # Opposing speed changes can cancel at the two ends. A p-fold
        # knot clamps each piece, so its adjacent rows give the two
        # one-sided tangents. Keep whole-piece coordinates even when
        # a trim excludes the knot itself.
        lo, hi = sorted((first[axis], last[axis]))
        i = 0
        for j in (*cuts, len(rows)-1):
            left, right = t[degree+i], t[degree+j]
            if left < hi and lo < right:
                piece = rows[i:j+1]
                sites = list(_speed_minima(t[i:j+degree+2], degree, piece, cut))
                if len(cuts) and not ev.rational:
                    sites.extend(_polynomial_speed_probe(piece, degree, left, right, cut))
                for u in sites:
                    if lo < u < hi:
                        fraction = (u-first[axis]) / (last[axis]-first[axis])
                        yield a + (b-a)*fraction
            i = j
    if not ev.rational:
        return
    w = rows[:, :, 3]
    sites, root = _span_rule(max(ev.p, ev.q))
    s = root / (sites + 1)

    def growth(weights):
        # Bound w_i by w_0 * r^i. On the first span, Bezier control i
        # blends only controls 0..i. The end basis therefore retains at
        # least (1-s)^degree at the inverse rational map of s.
        return max(1., max((float(weights[i]) / float(weights[0]))**(1/i)
                           for i in range(1, degree+1)))

    def weight(i):
        return w[i, 0] if blend is None else w[i] @ blend[0]

    def endpoint(x, value, neighbour, knot):
        # At a clamped end or p-fold knot the inward derivative uses
        # just the adjacent pole and the width of its knot span.
        slope = degree * (neighbour-value) / abs(knot-x)
        return x, float(value), float(slope)

    ends = []
    for uv, side, reverse, a, b in (
            (first, start, backward, bounds[0], bounds[1]),
            (last, end, not backward, bounds[-1], bounds[-2])):
        # Both ends of a short trim can be within tolerance of one corner.
        if side[axis] is None or (start[axis] == end[axis] and t[0] < uv[axis] < t[-1]):
            x = uv[axis]
            idx, basis, slope = _trim_basis(t, degree, x, reverse, with_slope=True)
            rows = basis @ w[idx]
            if blend is not None:
                rows = rows @ blend[:2].T
            ends.append((x, float(rows[0, 0]), float(slope @ weight(idx))))
        else:
            rows = (w if side[axis] == 0 else w[::-1])[:degree+1]
            x, knot = (t[0], t[degree+1]) if side[axis] == 0 else (t[-1], t[-degree-2])
            if blend is not None:
                rows = rows @ blend[:2].T
            ends.append(endpoint(x, rows[0, 0], rows[1, 0], knot))
        boundary = growth(rows[:, 0])
        yield a + (b-a) * (s / (boundary*(1-s) + s))
        # The transverse derivative also depends on the first interior
        # row. Its weight sum can grow faster than the boundary's, hiding
        # a curvature jump through the squared transverse speed. Keep
        # the boundary probe and add a closer one only in that case.
        interior = growth(rows[:, 1])
        if interior > boundary:
            yield a + (b-a) * (s / (interior*(1-s) + s))

    # For Bezier weights proportional to r**i, x = r*u/(1-u+r*u)
    # turns the rational Bernstein basis into the polynomial one. Probe
    # its interior maxima x=i/degree. Use the ends of the entire trim
    # since knot insertion preserves their weights. For other profiles
    # these are extra samples only.
    def modes(a, b, left, right, *, piece=True):
        xa, wa, da = left
        xb, wb, db = right
        if piece:
            for s in _rational_weight_modes(t, degree, boundary_weights, xa, xb, weight_modes,
                                            inward=inward_weights):
                yield a + (b-a)*s
        if wa == wb:
            return

        def sites(p):
            r = wb**(1/p) / wa**(1/p)
            for i in range(1, p):
                yield a + (b-a) * (i / (i + (p-i)*r))

        yield from sites(degree)
        # Degree elevation preserves W. For W=(c+d*u)^q, W/W' is
        # affine with slope 1/q. The two inward derivatives have
        # opposite signs, so negate both terms in the change. For other
        # weights this only suggests extra sites, never a bound.
        if not (da < 0 < db or db < 0 < da):
            return
        change = -wb/db - wa/da
        width = abs(float(xb-xa))
        if width/degree < change < width:
            q = round(width / change)
            if 1 < q < degree:
                yield from sites(q)

    if degree <= 1:
        return
    boundary_weights = w[:, 0] if blend is None else w @ blend[0]
    inward_weights = w[:, 1] if blend is None else w @ blend[1]

    # At a knot of multiplicity p the two pieces share one control
    # row but can have independent weight progressions. They can even
    # cancel over the whole edge. Ignore lower multiplicities so ordinary
    # knot insertion inside a piece preserves these probes.
    interior = t[degree+1:-degree-1]
    if len(cuts):
        lo, hi = sorted((first[axis], last[axis]))
        cuts = cuts[(lo < interior[cuts-1]) & (interior[cuts-1] < hi)]
    if len(cuts):
        # Keep the original end-weight estimates across the whole trim.
        yield from modes(bounds[0], bounds[-1], *ends, piece=False)

    a, left = bounds[0], ends[0]
    for i in cuts[::-1] if backward else cuts:
        x = interior[i-1]
        fraction = (x-first[axis]) / (last[axis]-first[axis])
        b = bounds[0] + (bounds[-1]-bounds[0]) * fraction
        # The shared weight can have a different derivative on each side.
        shared = weight(i)
        before = endpoint(x, shared, weight(i-1), t[i])
        after = endpoint(x, shared, weight(i+1), t[i+degree+1])
        yield from modes(a, b, left, after if backward else before)
        a, left = b, before if backward else after
    yield from modes(a, bounds[-1], left, ends[1])


def _join_spans(sides, weight_modes):
    """Intervals and special sites independent of the regular edge grid."""
    intervals, fixed, spans = [], [], []
    for edge, face, ev in sides:
        if not isinstance(ev, _BSplineFace):
            continue
        bounds, extra = _span_bounds(edge, face, ev)
        degree = max(ev.p, ev.q)
        # Splitting a sparse interval moves its interior probes. Keep
        # the previous sites too, so an existing peak cannot disappear.
        intervals.append((degree, bounds))
        if extra:
            split = np.unique(np.concatenate((bounds, extra)))
            if len(split) > len(bounds):
                intervals.append((degree, split))
                bounds = split
        if ev.wrap is None and edge is not None:
            fixed.extend(_side_probes(edge, face, ev, bounds, weight_modes))
        spans.append((degree, bounds))

    # A short interval can start at a knot of one face and end at a
    # knot of the other, even when each face alone is well sampled.
    if len(spans) == 2:
        (degree, base), (_, other) = sorted(spans, key=lambda s: (s[0], len(s[1])), reverse=True)
        if len(other) > 2 and not np.array_equal(base, other):
            # Coincident crossings can round differently on STEP readback.
            # Keep both originals, but don't subdivide a gap within
            # machine epsilon on the normalized edge.
            cuts = other[1:-1]
            i = 1 + np.searchsorted(base[1:-1], cuts)
            gap = np.minimum(cuts - base[i-1], base[i] - cuts)
            new = cuts[gap > np.finfo(float).eps * (base[-1] - base[0])]
            if len(new):
                intervals.append((degree, np.union1d(base, new)))
    return intervals, fixed


def _span_probes(sides, t, weight_modes=None, *, inspection=None, index=None):
    """Probe each face's spans and their common refinement in edge parameters."""
    if inspection is None:
        intervals, fixed = _join_spans(sides, weight_modes)
    else:
        intervals, fixed = inspection.join_spans(index, sides, weight_modes)
    # A span sparse at the first grade can be dense at the next.
    probes = list(fixed)
    for degree, bounds in intervals:
        probes.extend(_interval_probes(bounds, degree, t))
    return probes


def _interval_probes(bounds, degree, t):
    sites, root = _span_rule(degree)
    ends = []
    knots = bounds[1:-1]
    probes = [knots]
    # Even on a single panel span the clamped quintic end basis
    # falls to (12/13)^5 at the nearest default sample.
    if len(knots) or degree >= max(_PANEL_DEGREES):
        # Take the outermost first-kind Chebyshev node in the gap
        # between the vertex and the first uniform span probe.
        inset = root / (sites + 1)
        ends = [bounds[0] + inset * (bounds[1] - bounds[0]),
                bounds[-1] - inset * (bounds[-1] - bounds[-2])]
        if len(knots):
            # Transverse curvature divides by squared speed. Its peak
            # can sit just off the knot, even with matching tangents.
            # Probe the first Chebyshev root and interior extremum on
            # both sides, each scaled to its own span.
            widths = np.diff(bounds)
            for fraction in (root, np.sin(np.pi / (2 * sites))**2):
                offsets = fraction * widths
                probes.extend((knots - offsets[:-1], knots + offsets[1:]))
    if len(bounds) == 2 and len(t) > degree:
        return ends
    left, right = bounds[:-1], bounds[1:]
    count = np.searchsorted(t, right) - np.searchsorted(t, left, side="right")
    sparse = count <= degree
    # A peak can sit on a knot even when both adjacent spans have
    # enough interior samples. The caller merges coincident probes.
    probes.append(ends)
    if sparse.any():
        w = np.arange(1, sites + 1) / (sites + 1)
        interior = (1 - w) * left[sparse, None] + w * right[sparse, None]
        probes.append(interior.ravel())
    return np.concatenate(probes)


def _edge_uses(e, fa, fb, ids):
    from OCP.TopoDS import TopoDS
    # On a seam OCCT chooses the pcurve by edge orientation.
    other = TopoDS.Edge(e.Reversed()) if ids[0] == ids[1] else e
    return ((e, fa), (other, fb))


def _edge_parameters(edges, samples, ev, *, inspection=None):
    from OCP.BRep import BRep_Tool

    ts = np.linspace(0.0, 1.0, samples + 2)[1:-1]
    params = []
    weight_modes = {}
    for idx, e, fa, fb, ids in edges:
        t0, t1 = BRep_Tool.Range_s(e)
        t = t0 + ts * (t1 - t0)
        if ev:
            sides = ((edge, f, ev[i]) for (edge, f), i in zip(_edge_uses(e, fa, fb, ids), ids))
            extra = _span_probes(sides, t, weight_modes, inspection=inspection, index=idx)
            if extra:
                # Both sides often supply the same two insets. Sort
                # only the distinct extras and keep the regular grid first.
                probes = sorted(x for x in set(extra).difference(t) if t0 < x < t1)
                t = np.concatenate((t, probes))
        params.append(t)
    return params


def _edge_samples(topology, samples, ev, *, params=None):
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_REVERSED

    faces, edges, openEdges = topology
    if params is None:
        params = _edge_parameters(edges, samples, ev)
    offsets = np.cumsum([0] + [len(t) for t in params])
    n = offsets[-1]
    UV = [np.empty((n, 2)) for _ in range(2)]
    DUV = np.empty((n, 2))
    left = [np.empty_like(a, dtype=bool) for a in UV]
    fid = np.empty((n, 2), int)
    sgn = np.empty((n, 2))
    regular = np.zeros(n, bool)
    for r, (idx, e, fa, fb, ids) in enumerate(edges):
        t = params[r]
        s = slice(offsets[r], offsets[r + 1])
        regular[s.start:s.start + samples] = True
        for side, (edge, f) in enumerate(_edge_uses(e, fa, fb, ids)):
            uv, duv = _pcurve_samples(edge, f, t)
            UV[side][s] = uv
            # A forward wire keeps the face to its left in UV, so the
            # inward direction is (-dv, du), independent of face reversal.
            if ids[0] == ids[1]:
                # OriEdgeInFace returns the first occurrence for both.
                rev = (edge.Orientation() == TopAbs_REVERSED) != (f.Orientation() == TopAbs_REVERSED)
            else:
                rev = BRepTools.OriEdgeInFace_s(edge, f) == TopAbs_REVERSED
            left[side][s, 0] = duv[:, 1] < 0 if rev else duv[:, 1] > 0
            left[side][s, 1] = duv[:, 0] > 0 if rev else duv[:, 0] < 0
            if side == 0:
                DUV[s] = duv
            sgn[s, side] = -1.0 if f.Orientation() == TopAbs_REVERSED else 1.0
            fid[s, side] = ids[side]
    return {"faces": faces, "edges": edges, "open": openEdges, "samples": samples, "UV": UV, "DUV": DUV,
            "fid": fid, "sgn": sgn, "offsets": offsets, "regular": regular, "left": left}


def _evaluators(faces, need):
    ev = {}
    for k in need:
        ev[k] = _face_eval(faces[k])
    return ev


@njit(cache=True)
def _compressed_rows(x, first, second, lo, hi, start, stop, factor):
    """Find slow samples at both clamped ends in one pass, in input order."""
    # The ends are distinct, so one index per sample suffices. Fill
    # from both ends and reverse the second selection on return.
    rows = np.empty(len(x), np.intp)
    a, b = 0, len(x)
    for i in range(len(x)):
        f, s = first[i], second[i]
        speed = np.maximum(np.maximum(abs(f[0]), abs(f[1])), abs(f[2]))
        accel = np.maximum(np.maximum(abs(s[0]), abs(s[1])), abs(s[2]))
        limit = factor*speed
        left, right = accel*start, accel*stop
        # Match NumPy's NaN propagation and replay exceptional arithmetic
        # there, even when the site itself is away from the boundary.
        if not (np.isfinite(limit) and np.isfinite(left) and np.isfinite(right)):
            return None
        if x[i] == lo and left > limit:
            rows[a] = i
            a += 1
        elif x[i] == hi and right > limit:
            b -= 1
            rows[b] = i
    return rows[:a], rows[b:][::-1]


def _compressed_bezier(t, p, u, rates):
    """Cox-de Boor on one clamped span, with sites contiguous at each degree."""
    lo, hi = np.longdouble(t[p]), np.longdouble(t[p+1])
    x = u.astype(np.longdouble)
    left, right, width = x-lo, hi-x, hi-lo
    weights = np.empty((p+1, len(u)), np.longdouble)
    work = np.empty_like(weights)
    weights[0] = 1
    for k in range(1, p+1):
        # Every denominator is the same. Keep division before multiplication
        # for non-unit spans so the rounding matches the general recurrence.
        v = weights[:k]
        if width != 1:
            v /= width
        if k == p and rates is not None:
            np.multiply(p, v, out=rates.T)
        np.multiply(left, v, out=work[1:k+1])
        work[0] = 0
        v *= right
        work[:k] += v
        weights, work = work, weights
    return weights.T


def _compressed_basis(along, u, *, rates=None):
    """Blend clamped pole differences and optionally fill derivative weights.

    The final Cox-de Boor step uses exactly the p active weights needed
    for the derivative spline, including division by their knot widths.
    Multiply by p and apply to adjacent differences along the edge.
    """
    from scipy.interpolate import BSpline
    from scipy.sparse import csr_array

    # Rounding the weights to double before cancellation can tilt the slow
    # tangent enough to produce a spurious third-order break.
    t, p = along.t, along.k
    if np.finfo(np.longdouble).eps == np.finfo(float).eps or not np.isfinite(u).all():
        basis = BSpline.design_matrix(u, t, p, extrapolate=True)
        if rates is not None:
            lower = BSpline.design_matrix(u, t[1:-1], p-1, extrapolate=True)
            i = lower.indices
            rates[:] = (p * lower.data / (t[i+p+1] - t[i+1])).reshape(len(u), p)
        return basis

    n = len(t)-p-1
    indptr = np.arange(len(u)+1)*(p+1)
    if n == p+1 and t[0] == t[p] and t[n] == t[-1]:
        weights = _compressed_bezier(t, p, u, rates)
        indices = np.tile(np.arange(n), len(u))
        return csr_array((weights.ravel(), indices, indptr), shape=weights.shape)

    # As in _span_derivatives, search only interior knots. Each row
    # starts at span-p, even when extrapolating from an outer span.
    first = np.searchsorted(t[p+1:n], u, side="right")[:, None]
    knots = t[first + np.arange(1, 2*p+1)].astype(np.longdouble)
    x = u.astype(np.longdouble)[:, None]
    weights = np.empty((len(u), p+1), np.longdouble)
    weights[:, 0] = 1
    for k in range(1, p+1):
        # Each old basis function contributes to two adjacent columns.
        # Both knots straddle the chosen nonempty span, even at repeats.
        lo, hi = knots[:, p-k:p], knots[:, p:p+k]
        v = weights[:, :k] / (hi-lo)
        if k == p and rates is not None:
            np.multiply(p, v, out=rates)
        weights[:, 1:k+1] = (x-lo)*v
        weights[:, 0] = 0
        weights[:, :k] += (hi-x)*v
    indices = first + np.arange(p+1)
    return csr_array((weights.ravel(), indices.ravel(), indptr), shape=(len(u), n))


def _compressed_blends(along, u, weights):
    """Value and first derivative of a curve sharing the edge weights."""
    from scipy.sparse import csr_array

    p = along.k
    rates = np.empty((len(u), p), np.longdouble)
    basis = _compressed_basis(along, u, rates=rates)
    # Removing one knot at each end preserves each row's first index.
    indices = basis.indices.reshape(len(u), p+1)[:, :p].ravel()
    lower = csr_array((rates.ravel(), indices, np.arange(len(u)+1)*p),
                      shape=(len(u), basis.shape[1]-1))
    if weights is not None:
        basis.data *= weights[basis.indices]
        total = np.asarray(basis.sum(axis=1)).reshape(-1, 1)
        basis.data /= np.repeat(total, np.diff(basis.indptr))
        w = weights[:, None]
        dw = lower @ np.diff(w, axis=0)

    def blend(values):
        if np.all(values == values[0]):
            return np.broadcast_to(values[0], (len(u), 3))
        return basis @ values

    def rate(values, blended):
        if np.all(values == values[0]):
            return 0.
        if weights is None:
            return lower @ np.diff(values, axis=0)
        return (lower @ np.diff(w*values, axis=0) - dw*blended) / total

    return blend, rate


def _integer_basis(p, active):
    """Prepare Cox-de Boor weights up to a common integer factor on one span."""
    from math import comb, lcm
    from .stripefield import _integers

    scale, *knots = _integers([1., *active])
    bezier = knots[0] == knots[p-1] and knots[p] == knots[-1]
    if bezier:
        factors = [comb(p, k) for k in range(p+1)]
    else:
        # All sites use the same widths. Clearing their denominators
        # once per level leaves just integer linear factors in u.
        levels = []
        for k in range(1, p+1):
            lo, hi = knots[p-k:p], knots[p:p+k]
            common = lcm(*(b-a for a, b in zip(lo, hi)))
            levels.append([(a, b, common//(b-a)) for a, b in zip(lo, hi)])

    def evaluate(u):
        x, d = u.as_integer_ratio()
        # Align the site and cached knots without rounding either.
        common = lcm(scale, d)
        x *= common//d
        h = common//scale
        if bezier:
            a, b = x-knots[0]*h, knots[-1]*h-x
            # Build all powers from the two ends, including at a zero base.
            row = [1]
            for _ in range(p):
                row.append(row[-1]*a)
            power = 1
            for k in range(p-1, -1, -1):
                power *= b
                row[k] *= factors[k]*power
            return row

        row = [1]
        for level in levels:
            new = [0]*(len(row)+1)
            for r, (lo, hi, factor) in enumerate(level):
                v = row[r]*factor
                new[r] += (hi*h-x)*v
                new[r+1] += (x-lo*h)*v
            row = new
        return row

    return evaluate


def _projected_steps(along, poles, weights):
    """Blend pole steps and remove the first step's direction before rounding."""
    from bisect import bisect_right
    from .stripefield import _integers

    p, t = along.k, along.t
    interior = t[p+1:-p-1]

    @lru_cache(1)
    def support(i):
        # Adjacent sites often use the same net. Include a unit
        # coordinate to recover its length scale after clearing denominators.
        block = slice(i, i+p+1)
        net = poles[:, block]
        values = _integers([1., *net.ravel()])
        xyz = values[1:].reshape(net.shape)
        w = None if weights is None else _integers(weights[block])
        evaluate = _integer_basis(p, t[i+1:i+2*p+1])
        return xyz[1:] - xyz[0], values[0], w, evaluate

    def project(u, pivot):
        steps, scale, w, evaluate = support(bisect_right(interior, u))
        # Mixed signed and unsigned integer ranges can infer float64.
        basis = np.asarray(evaluate(u), dtype=object)
        if w is not None:
            basis *= w
        # For each offset B compute B - A*(B[pivot]/A[pivot]) as
        # integer minors. The first step A and B share a weight sum.
        first, *rest = (basis @ steps).tolist()
        a = first[pivot]
        denom = a*sum(basis)*scale
        if not denom:
            return None
        return np.asarray([[(a*b - row[pivot]*f)/denom for f, b in zip(first, row)]
                           for row in rest], dtype=np.longdouble)

    return project


def _compressed_partials(face, ev, uv, left, D):
    """Choose local transverse coordinates for stable clamped edge sections."""
    from OCP.BRep import BRep_Tool

    if ev.wrap is not None or not ev._end_spans:
        return
    compiled = hasattr(_compressed_rows, "py_func") and _jit_errors_ok()
    factor = np.finfo(float).eps**(-1/10)
    for axis, (cross, along) in enumerate(((ev._Bu, ev._Bv), (ev._Bv, ev._Bu))):
        t, p = cross.t, cross.k
        if p < 2 or t[0] != t[p] or t[-1] != t[-p-1]:
            continue
        # For speed h and order-one acceleration on a unit span, a
        # tangent error e tilts the normal by O(e/h), perturbing normal
        # curvature by O(e/h³) and its arclength rate by O(e/h⁵).
        # Switch arithmetic when this can cost half the mantissa.
        first, second = D[1-axis, axis], D[2-2*axis, 2*axis]
        first_span, last_span = t[p+1]-t[0], t[-1]-t[-p-2]
        x = uv[:, axis]
        selected = None
        if compiled:
            selected = _compressed_rows(x, first, second, t[0], t[-1], first_span, last_span, factor)
        if selected is None:
            speed = np.max(np.abs(first), axis=1)
            accel = np.max(np.abs(second), axis=1)
            selected = (np.flatnonzero((x == t[0]) & (accel*first_span > factor*speed)),
                        np.flatnonzero((x == t[-1]) & (accel*last_span > factor*speed)))
        for end, span, rows in ((0, first_span, selected[0]), (-1, last_span, selected[1])):
            if not len(rows):
                continue
            # The first three rows must share an along-edge weight
            # profile, up to a constant per row. Include the fourth
            # when possible to difference the third derivative too.
            net = ev.A.swapaxes(0, axis)
            step = 1 if end == 0 else -1
            n = min(4, p+1)
            w1 = w2 = w3 = 1.
            if ev.rational:
                w = net[::step][:n, :, 3].astype(np.longdouble)
                ratios = w[1:] / w[0]
                if not np.all(ratios[:2] == ratios[:2, :1]):
                    continue
                w1, w2 = ratios[:2, 0]
                if n == 4:
                    if np.all(ratios[2] == ratios[2, 0]):
                        w3 = ratios[2, 0]
                    else:
                        n = 3
            # Get the original poles. Even translating the entire net
            # by one corner can round away part of a small pole step.
            g = BRep_Tool.Surface_s(face)
            start = 1 if end == 0 else len(net)
            poles = np.array([[g.Pole(i, j).Coord() if axis == 0 else g.Pole(j, i).Coord()
                               for j in range(1, net.shape[1]+1)]
                              for i in range(start, start+n*step, step)], dtype=np.longdouble)
            delta = poles[1:] - poles[0]
            slope = step*p/span
            c1, c2 = cross(t[end], 2)[::step][1:3]
            dw = slope*(w1-1)
            d = slope*w1*delta[0]
            dd = c1*w1*delta[0] + c2*w2*delta[1] - 2*dw*d
            u = ev._parameters(*uv[rows].T, left[rows])[1-axis]
            weights = w[0] if ev.rational else None
            blend, rate = _compressed_blends(along, u, weights)

            third = D[3-3*axis, 3*axis]
            if p == 2 or n == 4:
                ddw = c1*(w1-1) + c2*(w2-1)
                ddd = -3*(dw*dd + ddw*d)
                if n == 4:
                    a, b, c = cross(t[end], 3)[::step][1:4]
                    ddd += a*w1*delta[0] + b*w2*delta[1] + c*w3*delta[2]
                jerk = blend(ddd)
            else:
                jerk = third[rows]

            # Reparameterize locally with derivatives (1, -q, 3q²-r).
            # This preserves section geometry while removing the large
            # tangential terms before division by powers of the speed.
            velocity = blend(d)
            idx = np.arange(len(rows)), np.argmax(np.abs(velocity), axis=1)
            speed_at = velocity[idx]

            def ratio(values):
                return np.divide(values[idx], speed_at, out=np.zeros_like(speed_at),
                                 where=speed_at != 0)[:, None]

            acceleration = blend(dd)
            q = ratio(acceleration)
            reduced = acceleration - q*velocity
            # Subtract a common tangent direction before blending too.
            # The pivot residual restores its contribution if the tangent
            # turns along the edge, and vanishes for a fixed direction.
            i, k = np.unravel_index(np.abs(d).argmax(), d.shape)
            if d[i, k]:
                direction = d[i]/d[i, k]
                transverse = blend(dd - dd[:, k, None]*direction)
                drift = blend(d - d[:, k, None]*direction)
                reduced = transverse - q*drift + reduced[:, k, None]*direction
            # At extreme compression the h^-5 amplification above can
            # exhaust even the working precision. Also check compression
            # before any local geometric reweighting. On a unit span
            # r*t/(1+(r-1)*t) takes q to r*q - 2*(r-1).
            scaled = q[:, 0]*span
            limit = np.finfo(np.longdouble).eps**(-1/5)
            suspect = np.abs(scaled) > limit
            if ev.rational:
                suspect |= np.abs(scaled + 2*step*(w1-1)) > w1*limit
            # Opposing pole steps can cancel even at moderate q. The
            # difference between blending magnitudes and taking the
            # magnitude after blending measures the cancelled terms.
            # q multiplies their roundoff in the reduced acceleration.
            # Switch when this can cost half the available digits of
            # a dot product with along.k + 1 active weights.
            cancelled = np.max(blend(np.abs(d)) - np.abs(velocity), axis=1)
            precision = (along.k+1)*np.finfo(np.longdouble).eps
            suspect |= np.abs(q[:, 0])*cancelled*np.sqrt(precision) > np.max(np.abs(reduced), axis=1)
            if suspect.any():
                project = _projected_steps(along, poles, weights)
                jerk = jerk.copy()
                for j in np.flatnonzero(suspect):
                    offsets = project(u[j], idx[1][j])
                    if offsets is None:
                        continue
                    # The first pole step projects to zero, including
                    # the terms in d from the rational quotient rule.
                    reduced[j] = c2*w2*offsets[0]
                    if n == 4:
                        jerk[j] = b*w2*offsets[0] + c*w3*offsets[1] - 3*dw*reduced[j]
                    elif p == 2:
                        jerk[j] = -3*dw*reduced[j]
            jerk = jerk - 3*q*reduced
            r = ratio(jerk)
            first[rows], second[rows] = velocity, reduced
            third[rows] = jerk - r*velocity
            # Subtracting two nearly coincident rows after differentiating
            # the entire surface loses bits that q then amplifies.
            mixed = rate(d, velocity)
            D[1, 1][rows] = mixed
            D[2-axis, 1+axis][rows] = rate(dd, acceleration) - q*mixed
            if np.all(d == d[0]):
                D[1+axis, 2-axis][rows] = 0


def _derivs_for(S, ev, side):
    """Local section derivatives per face, preserving first-order UV directions."""
    ids = S["fid"][:, side]
    offsets = S["offsets"]
    # All probes of one edge have the same face on this side. Coalesce
    # adjacent edges so their UVs and trim limits stay views.
    groups = {}
    for start, stop in zip(offsets, offsets[1:]):
        if start == stop:
            continue
        runs = groups.setdefault(int(ids[start]), [])
        if runs and runs[-1].stop == start:
            start = runs.pop().start
        runs.append(slice(start, stop))

    # Edge ranges partition the output. Only interleaved faces need
    # index arrays to preserve a single batch in the original order.
    out = {k: np.empty((len(ids), 3)) for k in _DERIV}
    for face in sorted(groups):
        runs = groups[face]
        rows = runs[0] if len(runs) == 1 else np.concatenate([np.arange(r.start, r.stop) for r in runs])
        evaluator = ev[face]
        uv = S["UV"][side][rows]
        D = (evaluator.derivs(uv, S["left"][side][rows]) if isinstance(evaluator, _BSplineFace)
             else evaluator.derivs(uv))
        if isinstance(evaluator, _BSplineFace) and "faces" in S:
            _compressed_partials(S["faces"][face], evaluator, uv, S["left"][side][rows], D)
        for key in _DERIV:
            out[key][rows] = D[key]
    return out


def _halves(p):
    """de Casteljau at 1/2, first the left Bezier span, then the right."""
    from math import comb
    left = np.array([[comb(i, j) / 2**i for j in range(p + 1)] for i in range(p + 1)])
    return np.vstack((left, left[::-1, ::-1]))


# One subdivision matrix per degree encountered on an OCCT face.
_split_halves = cache(_halves)


@njit(cache=True)
def _bernstein_weights(t, p, span, start, stop):
    """Cox-de Boor in a single square of Bernstein coefficients per span."""
    weights = np.zeros((len(span), p+1, p+1))
    factors = np.empty((p, 4))
    for s, m in enumerate(span):
        w = weights[s]
        w[0, 0] = 1.
        for k in range(1, p+1):
            for j in range(k):
                lo, hi = t[m+1-k+j], t[m+1+j]
                factors[j, 0] = (hi-start[s]) / (hi-lo)
                factors[j, 1] = (start[s]-lo) / (hi-lo)
                factors[j, 2] = (hi-stop[s]) / (hi-lo)
                factors[j, 3] = (stop[s]-lo) / (hi-lo)
            # A coefficient feeds its own cell and the three neighbours
            # to the right and below. Descend both indices to preserve
            # unread values and NumPy's order of the four additions.
            for r in range(k-1, -1, -1):
                left, right = (k-r)/k, (r+1)/k
                for j in range(k-1, -1, -1):
                    a, b = w[r, j]*left, w[r, j]*right
                    w[r, j] = a*factors[j, 0]
                    w[r, j+1] += a*factors[j, 1]
                    w[r+1, j] += b*factors[j, 2]
                    w[r+1, j+1] += b*factors[j, 3]
    return weights


def _bernstein_rows(basis, counts, interval=None):
    """Cox-de Boor in Bernstein form on all nonempty spans at once.

    Build only the active basis functions on each span. Repeated knot
    insertion would copy the growing coefficient matrix at every knot.
    """
    t, p = basis.t, basis.k
    span = np.cumsum(counts)[:-1] - 1
    if interval is not None:
        start, stop = interval
        span = span[(t[span] < stop) & (t[span+1] > start)]
    # Restrict each linear factor to the retained part of its span.
    # Its Bernstein coefficients are its two endpoint values, still
    # using the original knot denominators even for two cuts in one span.
    ends = t[span], t[span+1]
    if interval is not None:
        ends = np.maximum(ends[0], start), np.minimum(ends[1], stop)
    if _spline_row_jit():
        weights = _bernstein_weights(t, p, span, *ends)
    else:
        weights = _bernstein_weights_numpy(t, p, span, ends)
    active = span[:, None] - np.arange(p, -1, -1)
    return (weights @ basis.c[active]).reshape(-1, basis.c.shape[1])


def _bernstein_weights_numpy(t, p, span, ends):
    weights = np.ones((len(span), 1, 1))  # span, Bernstein row, active basis
    for k in range(1, p+1):
        i = span[:, None] - np.arange(k-1, -1, -1)
        lo, hi = t[i], t[i+k]  # every interval contains the span
        out = np.zeros((len(span), k+1, k+1))
        # Multiply each old basis by the two linear factors of the
        # recurrence. Their endpoint values contribute to rows r and r+1.
        fraction = np.arange(1, k+1) / k
        for side, scale in enumerate((fraction[::-1], fraction)):
            x = ends[side][:, None]
            rows = weights * scale[:, None]
            out[:, side:side+k, :-1] += rows * ((hi-x)/(hi-lo))[:, None, :]
            out[:, side:side+k, 1:] += rows * ((x-lo)/(hi-lo))[:, None, :]
        weights = out
    return weights


def _bezier_spans(basis, *, allow_c0=False, rational=False, interval=None):
    """Extract clamped Bezier spans, requiring C1 unless only positions matter."""
    p = basis.k
    t, count = np.unique(basis.t, return_counts=True)
    interior = count[1:-1].max(initial=0)
    # A restricted interval is used only to bound positions on a crop.
    limit = p if allow_c0 or interval is not None else p-1
    if count[0] != p + 1 or count[-1] != p + 1 or interior > limit:
        return None
    # The endpoint formulas below recover four through six poles.
    # At a C0 knot even the tangents can differ between spans.
    # Keep convex combinations for weights, avoiding cancellation.
    if rational or interval is not None or p < 3 or p > 5 or interior == p:
        return _bernstein_rows(basis, count, interval)
    # Quartics and quintics at C1 need separate second derivatives.
    if p >= 4 and interior == p-1:
        return _insert_spans(basis, t, count)
    B, D = basis(t), basis(t, 1)
    h = np.diff(t)[:, None]
    left = [B[:-1], B[:-1] + h / p * D[:-1]]
    right = [B[1:], B[1:] - h / p * D[1:]]
    if p >= 4:
        # At the start P'' = p(p-1) (P2 - 2 P1 + P0) / h².
        second = h**2 / (p * (p - 1))
        D2 = basis(t, 2)
        left.append(2 * left[1] - left[0] + second * D2[:-1])
        if p == 5:
            right.append(2 * right[1] - right[0] + second * D2[1:])
    return np.stack(left + right[::-1], axis=1).reshape(-1, B.shape[1])


def _control_drift(e, axis, basis, delta):
    """Bound each coordinate change using the polynomial derivative poles."""
    p, t = basis.k, basis.t
    width = t[p+1:-1] - t[1:-p-1]
    if np.any(width <= 0):
        return np.inf
    diff = np.diff(e.A, axis=axis).swapaxes(0, axis)
    return delta * p * np.max(np.abs(diff) / width[:, None, None])


def _knot_trim(face, e, tol):
    """Return retained knot cells and the remaining spatial error budget.

    Validate *both* endpoints and entire pcurve hulls. A bowed spline
    may have endpoints on the same knot line yet cross a span between
    them. Allow STEP roundoff only if the derivative hull bounds its
    spatial effect within the existing box tolerance.
    """
    u, v = np.unique(e.tu), np.unique(e.tv)
    # A simple outline on this lattice can use at most every unit edge.
    edges = (len(u)-1)*len(v) + (len(v)-1)*len(u)
    boxes = _trim_boxes(face, 2*edges + 1)
    if boxes is None:
        return None
    indices = []
    drift, growth = 0., 1.
    for axis, (knots, basis) in enumerate(((u, e._Bu), (v, e._Bv))):
        span = np.min(np.diff(knots))
        if span <= 2 * _UV_TOL:
            return None
        x = boxes[0][:, :, axis]
        i = np.searchsorted((knots[1:] + knots[:-1])/2, x)
        delta = np.max(np.abs(x - knots[i]))
        if delta > _UV_TOL:
            return None
        indices.append(i)
        if delta:
            drift += _control_drift(e, axis, basis, delta)
            # Just outside the support, absolute Bernstein weights sum
            # to (1 + 2*overshoot/span)**p instead of one.
            growth *= (1 + 2 * delta / span)**basis.k
    tol -= drift * growth
    i, j = indices
    if not tol > 0 or np.any((i[:, 0] == i[:, 1]) == (j[:, 0] == j[:, 1])):
        return None
    # No outline crosses an open cell beyond the rounding allowance.
    # One interior query therefore decides the entire Bezier rectangle.
    x, y = (u[:-1] + u[1:])/2, (v[:-1] + v[1:])/2
    uv = np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x))))
    keep = _inside(face, uv)
    if keep.all() or not keep.any():
        return None
    # Check both directions of the correspondence. In particular, a
    # tiny hole or slit must not disappear in the rounding above.
    mask = keep.reshape(len(x), len(y))
    for cells, along, across in ((mask, i, j), (mask.T, j, i)):
        border = np.diff(cells, axis=0, prepend=False, append=False)
        traced = np.zeros_like(border)
        for (a, b), (c, d) in zip(along, across):
            if a == b:
                traced[a, min(c, d):max(c, d)] = True
        if not np.array_equal(traced, border):
            return None
    return keep, tol


def _insert_spans(basis, t, counts):
    """Extract clamped Bezier spans by inserting knots up to multiplicity p."""
    from scipy.interpolate import insert
    p = basis.k
    for x, m in zip(t[1:-1], counts[1:-1]):
        if m < p:
            basis = insert(x, basis, p-m)
    rows = p*np.arange(len(t)-1)[:, None] + np.arange(p+1)
    return basis.c[rows.ravel()]


@lru_cache(maxsize=_BASIS_AXES)
def _trim_span_template(knots, degree):
    """Knot insertion on an identity basis, independent of poles and trim."""
    full = np.frombuffer(knots)
    basis = _identity_basis(full, degree, len(full) - degree - 1)
    t, counts = np.unique(full, return_counts=True)
    rows = _insert_spans(basis, t, counts)
    rows.flags.writeable = False
    return rows


def _quarter_nets(e, nets):
    """Bisect each scalar patch in U and V, with V varying fastest."""
    a, b = e.p+1, e.q+1
    kids = (_split_halves(e.p) @ nets @ _split_halves(e.q).T).reshape(-1, 2, a, 2, b)
    return kids.transpose(0, 1, 3, 2, 4).reshape(-1, a, b)


@njit(cache=True)
def _concave_rows(nets):
    """Reduce second differences in place of allocating two difference grids per axis."""
    n, a, b = nets.shape
    along_u = np.empty(n, dtype=np.bool_)
    for k in range(n):
        u = v = np.inf
        for i in range(a):
            for j in range(b):
                x = nets[k, i, j]
                # Match np.diff twice, including at nearly tied curvatures.
                if i >= 2:
                    y = nets[k, i-1, j]
                    d = (x-y) - (y-nets[k, i-2, j])
                    if not np.isfinite(d):
                        return None
                    u = min(u, d)
                if j >= 2:
                    y = nets[k, i, j-1]
                    d = (x-y) - (y-nets[k, i, j-2])
                    if not np.isfinite(d):
                        return None
                    v = min(v, d)
        u *= (a-1)*(a-2)
        v *= (b-1)*(b-2)
        if not np.isfinite(u) or not np.isfinite(v):
            return None
        along_u[k] = u <= v
    return along_u


def _concave_u(e, nets):
    """Choose a split direction from the most negative second difference."""
    if nets.dtype == np.float64 and _spline_row_jit():
        along_u = _concave_rows(nets)
        if along_u is not None:
            return along_u
    u = e.p * (e.p-1) * np.diff(nets, n=2, axis=1).min(axis=(1, 2))
    v = e.q * (e.q-1) * np.diff(nets, n=2, axis=2).min(axis=(1, 2))
    return u <= v


def _bisect_nets(e, nets, *, along_u=None):
    """Bisect each scalar patch in the direction of greater possible concavity."""
    a, b = e.p+1, e.q+1
    # A linear span attains both extrema at its ends. Split only
    # across the rulings, even when they twist from one end to the other.
    if min(e.p, e.q) == 1:
        n_u = len(nets) if e.q == 1 else 0
    else:
        if along_u is None:
            along_u = _concave_u(e, nets)
        n_u = np.count_nonzero(along_u)
    # Once all surviving spans split the same way, skip gathering and
    # scattering an entire batch (twice for homogeneous coordinates).
    if n_u == len(nets):
        return (_split_halves(e.p) @ nets).reshape(-1, a, b)
    if not n_u:
        both_v = nets @ _split_halves(e.q).T
        return both_v.reshape(-1, a, 2, b).swapaxes(1, 2).reshape(-1, a, b)
    kids = np.empty((len(nets), 2, a, b))
    kids[along_u] = (_split_halves(e.p) @ nets[along_u]).reshape(-1, 2, a, b)
    both_v = nets[~along_u] @ _split_halves(e.q).T
    kids[~along_u] = both_v.reshape(-1, a, 2, b).swapaxes(1, 2)
    return kids.reshape(-1, a, b)


def _rim_points(e, uv):
    """Attained positions in the same local frame as the control hulls."""
    rows = e._Bu(uv[:, 0]) @ e.A.transpose(2, 0, 1)
    points = np.einsum('cij,ij->ic', rows, e._Bv(uv[:, 1]))
    return points[:, :3] / points[:, 3:] if e.rational else points


@njit(cache=True)
def _bisect_rim(a, b, x, y, pad, lo, hi, tol, limit):
    """Gather only live edges, in left-half then right-half order."""
    live = np.empty(len(a), np.intp)
    n = 0
    for i in range(len(a)):
        keep = False
        for j in range(3):
            mid = (x[i, j] + y[i, j]) / 2
            upper, lower = mid + pad[i, j], mid - pad[i, j]
            if not (np.isfinite(upper) and np.isfinite(lower)):
                return None
            if upper > hi[j] + tol or lower < lo[j] - tol:
                keep = True
        if keep:
            live[n] = i
            n += 1
    if n > limit:
        return None

    u, v = np.empty((2, 2*n, 2))
    p, q, error = np.empty((3, 2*n, 3))
    for k in range(n):
        i = live[k]
        for j in range(2):
            u[k, j], v[n+k, j] = a[i, j], b[i, j]
            v[k, j] = u[n+k, j] = (a[i, j] + b[i, j]) / 2
        for j in range(3):
            # The caller evaluates the shared midpoint for q[k] and p[n+k].
            p[k, j], q[n+k, j] = x[i, j], y[i, j]
            error[k, j] = error[n+k, j] = pad[i, j] / 4
    return u, v, p, q, error


def _rim_extrema(e, lines, second, tol):
    """Enclose all six extrema along straight UV edges, including across knots."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    uv = lines.reshape(-1, 2)
    a, b = lines.transpose(1, 0, 2)
    # The linear interpolant on [0,1] is accurate to M*t*(1-t)/2
    # for |f''| <= M. The middle quadratic Bernstein ordinate thus
    # differs from the endpoint average by at most M/4 on each axis.
    du, dv = np.abs(b-a).T
    pad = np.column_stack((du**2, 2*du*dv, dv**2)) @ second / 4
    values = _rim_points(e, uv)
    lo, hi = values.min(axis=0), values.max(axis=0)
    x, y = values[::2], values[1::2]
    limit = _BASIS_CACHE_MAX_ENTRY // (2 * max(e.A.shape[0], 3*e.A.shape[1]) * 8)
    compact = _spline_row_jit()
    if compact:
        # Match the child layout once so the first level needs no separate compilation.
        a, b, x, y = map(np.ascontiguousarray, (a, b, x, y))
    for _ in range(np.finfo(float).nmant):
        children = _bisect_rim(a, b, x, y, pad, lo, hi, tol, limit) if compact else None
        if children is not None:
            a, b, x, y, pad = children
            n = len(a) // 2
            if not n:
                return np.r_[-lo, hi]
            z = _rim_points(e, b[:n])
            y[:n] = x[n:] = z
            lo, hi = np.minimum(lo, z.min(axis=0)), np.maximum(hi, z.max(axis=0))
            continue
        middle = (x+y)/2
        keep = np.any((middle + pad > hi + tol) | (middle - pad < lo - tol), axis=1)
        if not keep.any():
            return np.r_[-lo, hi]
        if keep.sum() > limit:
            break
        a, b, x, y = a[keep], b[keep], x[keep], y[keep]
        c = (a+b)/2
        z = _rim_points(e, c)
        lo, hi = np.minimum(lo, z.min(axis=0)), np.maximum(hi, z.max(axis=0))
        a, b = np.vstack((a, c)), np.vstack((c, b))
        x, y = np.vstack((x, z)), np.vstack((z, y))
        pad = np.tile(pad[keep]/4, (2, 1))
    return None


@njit(cache=True)
def _stationary_rows(nets, tol):
    """Test both derivative hulls without materializing the difference grids."""
    n, a, b = nets.shape
    keep = np.empty(n, np.bool_)
    for k in range(n):
        umin = vmin = np.inf
        umax = vmax = -np.inf
        for i in range(a):
            for j in range(b):
                x = nets[k, i, j]
                if i:
                    du = x - nets[k, i-1, j]
                    if not np.isfinite(du):
                        return None
                    umin, umax = min(umin, du), max(umax, du)
                if j:
                    dv = x - nets[k, i, j-1]
                    if not np.isfinite(dv):
                        return None
                    vmin, vmax = min(vmin, dv), max(vmax, dv)
        keep[k] = umin <= tol and umax >= -tol and vmin <= tol and vmax >= -tol
    return keep


def _stationary_mask(nets, tol):
    """Keep near-zero differences on either side of a stationary knot or split."""
    if nets.dtype == np.float64 and _spline_row_jit():
        keep = _stationary_rows(nets, tol)
        if keep is not None:
            return keep

    def possible(rows, dim):
        d = np.diff(rows, axis=dim)
        return (d.min(axis=(1, 2)) <= tol) & (d.max(axis=(1, 2)) >= -tol)

    # Preserve NumPy diagnostics, including skipping V for rows rejected in U.
    keep = possible(nets, 1)
    keep[keep] = possible(nets[keep], 2)
    return keep


_ENCLOSED = object()


def _enclosed_trim(face, e, nets, tol, reference, best):
    """Can neither this trim nor its kernel fallback extend the shell box?"""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    # The drift test has already bounded any excursion off the support
    # by tol. Compare in the same local frame as the shell reduction.
    delta = e.origin - reference
    if not (np.all(-nets.min(axis=(1, 2, 3)) - delta + tol < best[:3]) and
            np.all(nets.max(axis=(1, 2, 3)) + delta + tol < best[3:])):
        return False
    # Subdivision could run out of workspace. Require the same outer
    # box as booleans.box would use for such a face, ignoring any mesh.
    box = Bnd_Box()
    BRepBndLib.Add_s(face.face if isinstance(face, _CombFace) else face, box, False)
    return (not box.IsVoid() and not box.IsOpen() and
            np.all(reference - box.CornerMin().Coord() < best[:3]) and
            np.all(box.CornerMax().Coord() - reference < best[3:]))


def _polygon_extrema(face, e, nets, lines, gap, tol, *, shell=None):
    """A C1 panel reaches each extremum on the rim or at a stationary point."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    u, v = np.unique(e.tu), np.unique(e.tv)
    # Scale each derivative hull by its own span widths. Bound X, Y
    # and Z separately so a curved graph with constant X on an edge
    # doesn't force bisection along the entire edge to resolve min X.
    hu = np.repeat(np.diff(u), len(v)-1)[:, None, None]
    hv = np.tile(np.diff(v), len(u)-1)[:, None, None]
    if min(hu.min(), hv.min()) <= 2 * _UV_TOL:
        return None
    U = e.p * np.diff(nets, axis=2) / hu
    V = e.q * np.diff(nets, axis=3) / hv

    # Allow small STEP gaps and support overshoot only within the
    # spatial budget. Outside the support the absolute Bernstein
    # weights can sum to more than one.
    clipped = np.clip(lines, 0., 1.)
    du, dv = gap + np.max(np.abs(lines - clipped), axis=(0, 1))
    drift = du * np.abs(U).max() + dv * np.abs(V).max()
    budget = tol
    tol -= drift * (1 + 2*du/hu.min())**e.p * (1 + 2*dv/hv.min())**e.q
    if not tol > 0:
        return None
    if shell is not None and _enclosed_trim(face, e, nets, budget, *shell):
        return _ENCLOSED

    def peak(d):
        return np.abs(d).max(axis=(1, 2, 3))

    second = np.stack([peak((e.p-1) * np.diff(U, axis=2) / hu),
                       peak(e.q * np.diff(U, axis=3) / hv),
                       peak((e.q-1) * np.diff(V, axis=3) / hv)])
    best = _rim_extrema(e, clipped, second, tol)
    if best is None:
        return None

    nets = np.concatenate((-nets, nets))
    axis, patch = np.where(nets.max(axis=(2, 3)) > best[:, None] + tol)
    if not len(axis):
        return best, e.origin, True
    nets = nets[axis, patch]
    classifier = hi = None
    for _ in range(np.finfo(float).nmant):
        keep = _stationary_mask(nets, tol)
        if not keep.any():
            return best, e.origin, True
        nets, axis = nets[keep], axis[keep]
        if len(nets) * len(lines) * 8 > _BASIS_CACHE_MAX_ENTRY:
            break
        if hi is None:
            # Only surviving spans need a UV box. V varies fastest in _span_nets.
            i, j = divmod(patch[keep], len(v)-1)
            lo = np.column_stack((u[i], v[j]))
            hi = np.column_stack((u[i+1], v[j+1]))
            start, end = lines.transpose(1, 0, 2)
            normal = (end-start)[:, ::-1] * [-1., 1.]
            offset = (normal * start).sum(axis=1)
            lower, upper = np.minimum(start, end), np.maximum(start, end)
        else:
            lo, hi = lo[keep], hi[keep]
        # Separating axes for segment vs rectangle are u, v and the
        # segment normal. Only classify whole cells clear of every wire.
        mid = (lo+hi)/2
        eps = 2 * _UV_TOL
        meets = np.all((lower <= hi[:, None]+eps) & (upper >= lo[:, None]-eps), axis=2)
        meets &= np.abs(mid @ normal.T - offset) <= ((hi-lo)/2+eps) @ np.abs(normal).T
        cut = meets.any(axis=1)
        inside = np.zeros_like(cut)
        if not cut.all():
            # Reuse the classifier across levels, but query each new
            # clear cell at its own midpoint.
            if classifier is None:
                classifier = _classifier(face)
            inside[~cut] = _classify_points(classifier, mid[~cut])
            corners = nets[inside, ::e.p, ::e.q]
            np.maximum.at(best, axis[inside], corners.max(axis=(1, 2)))
        keep = (cut | inside) & (nets.max(axis=(1, 2)) > best[axis] + tol)
        if not keep.any():
            return best, e.origin, True
        nets = nets[keep]
        if 4 * nets.nbytes > _BASIS_CACHE_MAX_ENTRY:
            break
        nets = _quarter_nets(e, nets)
        axis = axis[keep].repeat(4)
        half = (hi[keep]-lo[keep])/2
        offsets = half[:, None] * [[0, 0], [0, 1], [1, 0], [1, 1]]
        lo = (lo[keep, None] + offsets).reshape(-1, 2)
        hi = lo + half.repeat(4, axis=0)
    return None


_KERNEL_RECTANGLE = object()


@njit(cache=True)
def _compact_rational(axis, num, den, values, peaks, best, tol, caps):
    """Update attained heights, then keep live children in subdivision order."""
    # A later sibling can raise the threshold for every patch on this side.
    # Only update best in this pass, so NumPy can repeat it on nonfinite
    # input or overflow without losing a child or changing a cap.
    for k in range(len(axis)):
        side = axis[k]
        height = best[side]
        for i in (0, -1):
            for j in (0, -1):
                x = values[k, i, j]
                if not np.isfinite(x):
                    return -1
                if x >= height:
                    height = x
        if not np.isfinite(height + tol):
            return -1
        best[side] = height
    n = 0
    for k in range(len(axis)):
        side = axis[k]
        height = peaks[k]
        if height > best[side] + tol:
            # n never passes k. Only overwrite discarded or already moved rows.
            if n != k:
                axis[n] = side
                for i in range(values.shape[1]):
                    for j in range(values.shape[2]):
                        num[n, i, j] = num[k, i, j]
                        den[n, i, j] = den[k, i, j]
                        values[n, i, j] = values[k, i, j]
            n += 1
        elif len(caps) and (height >= caps[side] or np.isnan(height)):
            # As in maximum.at, propagate NaNs and take the later value on ties.
            caps[side] = height
    return n


def _rational_extrema(e, nets, tol, *, upper=False):
    """Return attained maxima or, with upper=True, enclosing hull bounds."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    weight = nets[3]
    if not np.isfinite(nets).all() or np.any(weight <= 0):
        return _KERNEL_RECTANGLE
    # Positive weights make every point a convex combination of the
    # projected controls. Only the corner values are necessarily attained.
    xyz = nets[:3] / weight
    roots = np.concatenate((-xyz, xyz))
    best = roots[:, :, ::e.p, ::e.q].max(axis=(1, 2, 3))
    peaks = roots.max(axis=(2, 3))
    active = peaks > best[:, None] + tol
    if upper:
        # Each pruned patch still bounds part of the outer rectangle.
        # Retain its hull height to measure the remaining uncertainty.
        caps = np.where(active, -np.inf, peaks).max(axis=1)
    else:
        caps = best[:0]
    axis, patch = np.where(active)
    if not len(axis):
        return (caps if upper else best), e.origin, False
    compact = nets.dtype == np.float64 and _spline_row_jit()
    num = nets[axis % 3, patch]
    num[axis < 3] *= -1
    den = weight[patch]
    values = roots[axis, patch]
    for _ in range(np.finfo(float).nmant):
        if not len(axis):
            return (caps if upper else best), e.origin, False
        if 2 * (num.nbytes + den.nbytes) > _BASIS_CACHE_MAX_ENTRY:
            break
        # Cartesian differences only select a direction. Subdivision
        # itself must use the same linear map on numerator and weight.
        along_u = _concave_u(e, values) if min(e.p, e.q) > 1 else None
        num = _bisect_nets(e, num, along_u=along_u)
        den = _bisect_nets(e, den, along_u=along_u)
        values = num / den
        axis = axis.repeat(2)
        peaks = values.max(axis=(1, 2))
        if compact:
            n = _compact_rational(axis, num, den, values, peaks, best, tol, caps)
            if n >= 0:
                # The next workspace check counts only the retained prefixes.
                axis, num, den, values = axis[:n], num[:n], den[:n], values[:n]
                continue
        np.maximum.at(best, axis, values[:, ::e.p, ::e.q].max(axis=(1, 2)))
        keep = peaks > best[axis] + tol
        if upper:
            np.maximum.at(caps, axis[~keep], peaks[~keep])
        axis, num, den, values = axis[keep], num[keep], den[keep], values[keep]
    return _KERNEL_RECTANGLE


def _span_nets(e, U, V):
    """One (possibly homogeneous) control net per retained span pair."""
    a, b = e.p+1, e.q+1
    P = U @ e.A.transpose(2, 0, 1) @ V.T
    dims = P.shape[0]
    return P.reshape(dims, len(U) // a, a, len(V) // b, b).transpose(0, 1, 3, 2, 4).reshape(dims, -1, a, b)


def _strip_boxes(segments, n, close):
    """Keep each chord with its spline hull when every edge has one."""
    # The walk appends sorted hulls in wire order. On a mixed wire
    # retain all boxes separately because the hull indices need not match.
    paired = len(segments) == 2*n
    count = n if paired else len(segments)
    # Store each axis contiguously for the side reductions. Fill the
    # closing boxes directly, including the last-to-first junction.
    lo, hi = np.empty((2, 2, count + (n if close else 0)))
    start, end = segments[:count, 0].T, segments[:count, 1].T
    for boxes, op, side in ((lo, np.minimum, 0), (hi, np.maximum, 1)):
        op(start, end, out=boxes[:, :count])
        if paired:
            hulls = segments[n:, side].T
            op(boxes[:, :n], hulls, out=boxes[:, :n])
        if close:
            op(end[:, :n-1], start[:, 1:n], out=boxes[:, count:-1])
            op(end[:, n-1], start[:, 0], out=boxes[:, -1])
    return lo, hi


def _inset_strips(a, b, bounds):
    """Inset every tied nearest side up to its deepest box, then step inside."""
    u0, u1, v0, v1 = bounds
    left, right = b[0]-u0, u1-a[0]
    bottom, top = b[1]-v0, v1-a[1]
    depth = np.minimum(left, right)
    np.minimum(depth, bottom, out=depth)
    np.minimum(depth, top, out=depth)
    umin = np.where(left == depth, b[0], u0).max()
    umax = np.where(right == depth, a[0], u1).min()
    vmin = np.where(bottom == depth, b[1], v0).max()
    vmax = np.where(top == depth, a[1], v1).min()
    return (np.nextafter(umin, u1) if umin > u0 else umin,
            np.nextafter(umax, u0) if umax < u1 else umax,
            np.nextafter(vmin, v1) if vmin > v0 else vmin,
            np.nextafter(vmax, v0) if vmax < v1 else vmax)


def _crop_rectangles(face, bounds, *, include_hulls=False):
    """Enclose STEP corner roundoff assuming each gap closes inside its endpoint box."""
    from OCP.TopAbs import TopAbs_IN, TopAbs_OUT
    from OCP.TopoDS import TopoDS_Iterator
    from OCP.gp import gp_Pnt2d
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    limit = _BASIS_CACHE_MAX_ENTRY // (2 * 2 * 8)
    boxes = _trim_boxes(face, limit)
    shape = face.face if isinstance(face, _CombFace) else face
    extended = boxes is None
    if extended:
        # STEP can run an edge past its pcurve knots. Only extend a
        # polynomial hull when the caller checks its drift in space.
        # Never cache this walk for grid classification.
        boxes = _spline_boxes(shape, limit, affine_extensions=True,
                              polynomial_extensions=include_hulls)
        if boxes is None:
            return None
    segments, _, gap = boxes
    n = TopoDS_Iterator(shape).Value().NbChildren()
    a, b = _strip_boxes(segments, n, bool(gap[0] or gap[1]))
    u0, u1, v0, v1 = bounds
    if a[0].min() < u0 or b[0].max() > u1 or a[1].min() < v0 or b[1].max() > v1:
        if not (extended or include_hulls):
            return None
        # UVBounds can miss a spline excursion between endpoints.
        # Keep the endpoint and extension guards even when checking hulls in space.
        lower, upper = np.reshape(bounds, (2, 2)).T
        check = segments[:n] if include_hulls and not extended else segments
        if np.any(lower-check > _UV_TOL) or np.any(check-upper > _UV_TOL):
            return None
        lower = np.minimum(lower, a.min(axis=1))
        upper = np.maximum(upper, b.max(axis=1))
        bounds = lower[0], upper[0], lower[1], upper[1]
    u0, u1, v0, v1 = _inset_strips(a, b, bounds)
    # No boundary enters this rectangle. Confirm its interior is kept.
    if min(u1-u0, v1-v0) <= 2*_UV_TOL:
        return None
    classifier = _classifier(face)
    if classifier.Perform(gp_Pnt2d((u0+u1)/2, (v0+v1)/2)) != TopAbs_IN:
        return None
    if include_hulls and classifier.PerformInfinitePoint() != TopAbs_OUT:
        return None
    return (u0, u1, v0, v1), bounds


def _pcurve_spans(curve, a, b):
    """Extract a polynomial trim over its full edge range, including STEP overruns."""
    from math import expm1, log
    from scipy.interpolate import BSpline
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    p = curve.Degree()
    n = curve.NbPoles()
    if not a < b or n * (p+1)**2 * 8 > _BASIS_CACHE_MAX_ENTRY:
        return None
    t = _arr(curve.KnotSequence())
    lo, hi = max(a, t[p]), min(b, t[-p-1])
    if not lo < hi:
        return None
    poles = np.array([curve.Pole(i+1).Coord() for i in range(n)])
    spans = _bezier_spans(BSpline(t, poles, p), interval=(lo, hi))
    if spans is None or not len(spans):
        return None
    if a < lo or b > hi:
        # Measure each extension in widths of its retained end span.
        # At distance d the absolute Bernstein weights sum to (1+2d)^p.
        # Limit amplification of pole errors to one bit.
        limit = expm1(log(2.) / p) / 2
        left = (lo-a)/(min(hi, t[p+1])-lo) if a < lo else 0.
        right = (b-hi)/(hi-max(lo, t[-p-2])) if b > hi else 0.
        if max(left, right) > limit:
            return None
        _extend_end_spans(spans.reshape(-1, p+1, 2), left, right)
        if not np.isfinite(spans).all():
            return None
    return spans


def _pcurve_extrema(curve, a, b):
    """Return attained interior UV sites, a tight box and clipped Bezier spans.

    A STEP fit can oscillate between knots. Discard a span only if
    its whole control hull lies inside the box of attained points.
    """
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    p = curve.Degree()
    spans = _pcurve_spans(curve, a, b)
    if spans is None:
        return None
    nets = spans.reshape(-1, p+1, 2)
    ends = nets[[0, -1], [0, -1]]
    points = nets[1:, 0]
    for _ in range(np.finfo(float).nmant):
        if len(points):
            # Retain a witness for each direction, not every split.
            indices = np.concatenate((points.argmin(axis=0), points.argmax(axis=0)))
            points = points[indices]
        uv = np.vstack((ends, points))
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        # At machine resolution the last split may round back to its
        # endpoint. Keep the remaining hull, including any such gap.
        lower = np.minimum(lo, nets.min(axis=(0, 1)))
        upper = np.maximum(hi, nets.max(axis=(0, 1)))
        if np.all(lower >= np.nextafter(lo, -np.inf)) and np.all(upper <= np.nextafter(hi, np.inf)):
            return points, (lower, upper), spans.reshape(-1, p+1, 2)
        if 2 * nets.nbytes > _BASIS_CACHE_MAX_ENTRY:
            break
        keep = ((nets < lo) | (nets > hi)).any(axis=(1, 2))
        nets = (_split_halves(p) @ nets[keep]).reshape(-1, p+1, 2)
        points = np.vstack((points, nets[::2, -1]))
    return None


def _crop_rim(face, e, best, *, refine=False):
    """Sample attained rim points and optionally retain the UV box and hull."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopoDS import TopoDS, TopoDS_Iterator
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    shape = face.face if isinstance(face, _CombFace) else face
    wire = TopoDS.Wire(TopoDS_Iterator(shape).Value())
    # Midpoint and either a shared vertex or four UV extrema plus both ends.
    sites = (7 if refine else 2) * wire.NbChildren()
    if sites * max(e.A.shape[0], 4*e.A.shape[1]) * 8 > _BASIS_CACHE_MAX_ENTRY:
        return best, None, None
    starts, ends, uv, limits = [], [], [], []
    polygons = {}
    count = 4 * wire.NbChildren()  # Include all four corners of each UV gap.
    it = BRepTools_WireExplorer(wire)
    while it.More():
        edge = it.Current()
        curve = BRep_Tool.CurveOnSurface_s(edge, shape, 0., 0.)
        a, b = BRep_Tool.Range_s(edge, shape)
        # _spline_boxes already checked the curve types and ranges.
        if refine and isinstance(curve, Geom2d_BSplineCurve) and curve.NbPoles() > 2:
            result = _pcurve_extrema(curve, a, b)
            if result is None:
                return best, None, None
            interior, hull, arcs = result
            count += arcs.size // 2
            if count * 2 * 8 <= _BASIS_CACHE_MAX_ENTRY:
                polygons[len(starts)] = arcs
            uv.extend(interior)
            limits.extend(hull)
        if edge.Orientation() == TopAbs_REVERSED:
            a, b = b, a
        starts.append(curve.Value(a).Coord())
        ends.append(curve.Value(b).Coord())
        uv.append(curve.Value((a+b)/2).Coord())
        it.Next()
    bounds = None
    if refine:
        # Both endpoints of each gap belong to the outer enclosure.
        uv.extend(starts)
        uv.extend(ends)
        points = np.asarray(uv + limits)
        bounds = tuple(np.stack((points.min(axis=0), points.max(axis=0)), axis=1).ravel())
    else:
        uv.extend(start for i, start in enumerate(starts) if start == ends[i-1])
    xyz = _rim_points(e, np.asarray(uv))
    if not np.isfinite(xyz).all():
        return best, None, None
    rim = None
    if refine:
        # At a UV gap the adjacent pcurves approach different limits.
        # Credit a signed height only if both sides reach it.
        n = len(starts)
        left, right = np.roll(xyz[-n:], 1, axis=0), xyz[-2*n:-n]
        corners = np.minimum(np.c_[-left, left], np.c_[-right, right])
        best = np.maximum(best, corners.max(axis=0))
        xyz = xyz[:-2*n]
        if count * 2 * 8 <= _BASIS_CACHE_MAX_ENTRY:
            rim = starts, ends, polygons
    return np.maximum(best, np.r_[-xyz.min(axis=0), xyz.max(axis=0)]), bounds, rim


def _edge_peak_gap(Q, weight, x, y, gap, budget):
    """Tighten the signed gap when only row zero can exceed the trial height."""
    # Local x points into the span. Start at the support of x+y, then
    # rotate towards the edge until another pole limits the slope.
    # This keeps 0 <= m <= 1 even with nearly coincident y coordinates.
    start = np.argmin(x + y)
    dy = y - y[start]
    later = dy > 0
    m = np.max((x[start] - x[later]) / dy[later], initial=0.)
    # Recheck x >= c - m*y against every pole and gap corner, including
    # those outside this span.
    c = np.min(x + m*y)
    if not np.isfinite(c) or c <= 0:
        return gap

    # Divide by (1-x)^p. Dropping rows 2..p and using x/(1-x) >= x
    # bounds the result above by Q0(y) + p*(c-m*y)*Q1(y), as Q1 <= 0.
    # At x=1 the last row alone applies. The scaled denominator is at
    # least W0(y), so the positive part of the quotient is an upper
    # bound. Elevate W0 to the same degree as the numerator.
    p, q = Q.shape[0]-1, Q.shape[1]-1
    t = np.arange(q+2)/(q+1)
    curve = np.zeros((q+2, 2))
    curve[:-1] = (1-t[:-1, None]) * np.column_stack((Q[0] + p*c*Q[1], weight[0]))
    curve[1:] += t[1:, None] * np.column_stack((Q[0] + p*(c-m)*Q[1], weight[0]))
    if not np.isfinite(curve).all() or np.any(curve[:, 1] <= 0):
        return gap
    if curve[:, 0].max() <= 0:
        return budget
    # Follow only the higher child and keep the other hull in the
    # bound. The endpoints measure convergence of this auxiliary curve.
    # They need not be attained on the trim.
    split = _split_halves(q+1)
    other = 0.
    for _ in range(np.finfo(float).nmant):
        children = (split @ curve).reshape(2, -1, 2)
        values = children[:, :, 0] / children[:, :, 1]
        if not np.isfinite(values).all():
            return gap
        caps = values.max(axis=1)
        k = caps.argmax()
        other = max(other, caps[1-k])
        floor = max(values[k, 0], values[k, -1], other)
        if budget + floor >= gap:
            return gap
        if caps[k] <= other or (floor > 0 and caps[k] <= floor + budget):
            break
        curve = children[k]
    return min(gap, budget + max(other, caps[k]))


@njit(cache=True, error_model="numpy")
def _rim_strip_caps(rows, arcs, low, high, left, right, width):
    """Bound the bisected rows and retain the strip range met by each arc."""
    lo, hi = np.empty(len(rows)), np.empty(len(rows))
    for i in range(len(left)):
        mid = left[i] + (right[i]-left[i])/2
        if not left[i] < mid < right[i]:
            return None
        lo[2*i], hi[2*i] = left[i], mid
        lo[2*i+1], hi[2*i+1] = mid, right[i]

    # lo and hi stay sorted through bisection and pruning. Even with
    # gaps, a hull meets a contiguous slice of the surviving intervals.
    caps = np.full(len(rows), np.inf)
    first = np.empty(len(arcs), np.intp)
    stop = np.empty(len(arcs), np.intp)
    for k in range(len(arcs) + len(low)):
        if k < len(arcs):
            x, a, b = np.inf, np.inf, -np.inf
            for j in range(arcs.shape[1]):
                u, v = arcs[k, j, 0], arcs[k, j, 1]
                if not (np.isfinite(u) and np.isfinite(v)):
                    return None
                x, a, b = min(x, u), min(a, v), max(b, v)
        else:
            j = k - len(arcs)
            x, a, b = low[j, 0], low[j, 1], high[j, 1]
            if not (np.isfinite(x) and np.isfinite(a) and np.isfinite(b)):
                return None
        # Include a hull that just touches either end of a strip.
        start = np.searchsorted(hi, a)
        end = np.searchsorted(lo, b, side="right")
        if k < len(arcs):
            first[k], stop[k] = start, end
        for i in range(start, end):
            caps[i] = min(caps[i], x)
    # Replace the minimum inward distances by the largest control
    # ratios. An uncovered interval still has infinite distance.
    for i in range(len(rows)):
        x = caps[i] / width
        if not np.isfinite(x):
            return None
        cap = -np.inf
        for j in range(rows.shape[1]):
            c = (rows[i, j, 0] + max(x, 0.)*rows[i, j, 1]) / rows[i, j, 2]
            if not np.isfinite(c):
                return None
            cap = max(cap, c)
        caps[i] = cap
    return lo, hi, caps, first, stop


@njit(cache=True)
def _prune_rim(rows, lo, hi, caps, first, stop, arcs, excess):
    """Compact the fresh subdivision buffers in order, writing only behind the read head."""
    counts = np.empty(len(rows)+1, np.intp)
    counts[0] = 0
    n = 0
    for i in range(len(rows)):
        if caps[i] > excess:
            if n != i:
                lo[n], hi[n] = lo[i], hi[i]
                for j in range(rows.shape[1]):
                    for c in range(3):
                        rows[n, j, c] = rows[i, j, c]
            n += 1
        counts[i+1] = n
    if not n:
        return 0, 0

    # The prefix count changes across an arc's range iff a strip survives.
    m = 0
    for i in range(len(arcs)):
        if counts[stop[i]] > counts[first[i]]:
            if m != i:
                for j in range(arcs.shape[1]):
                    for c in range(2):
                        arcs[m, j, c] = arcs[i, j, c]
            m += 1
    return n, m


def _rim_peak(e, rows, normal, lo, hi, on_u, outline, axis, base, height):
    """Pair local edge bounds with attained heights along an oscillating trim."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    starts, ends, polygons = outline
    order = 1 if on_u else -1
    curves = []
    for spans in polygons.values():
        uv = spans[..., ::order]
        y = uv[:, :, 1]
        # Active knot intervals are sorted and can be disjoint. Include
        # hulls touching either side of a shared knot without a dense mask.
        crosses = (np.searchsorted(hi, y.min(axis=1)) <
                   np.searchsorted(lo, y.max(axis=1), side='right'))
        if crosses.any():
            curves.append(uv[crosses])
    # Subdivide a batch of like-degree curves with one linear map.
    if len({a.shape[1] for a in curves}) != 1:
        return None
    arcs = np.concatenate(curves)
    # Keep straight edges and UV gaps in their endpoint boxes. A curved
    # edge's chord need not be on the retained side of the trim.
    lines = np.delete(np.stack((starts, ends), axis=1), list(polygons), axis=0)
    bridges = np.stack((starts, np.roll(ends, 1, axis=0)), axis=1)
    boxes = np.concatenate((lines, bridges))[..., ::order]
    # Preserve small offsets during subdivision. Keep the tangent
    # coordinate in the original chart, even for a short knot span.
    width = normal[1] - normal[0]
    inward = np.sign(width)
    for uv in (arcs, boxes):
        uv[:, :, 0] = inward * (uv[:, :, 0] - normal[0])
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    # The outward ray from any retained point meets the boundary.
    # The smallest inward coordinate of all hulls crossing the tangent
    # interval therefore bounds x below, as in _edge_peak_gap.
    q, degree = rows.shape[1]-1, arcs.shape[1]-1
    site_bytes = max(e.A.shape[0], 4*e.A.shape[1]) * 8
    sparse = _spline_row_jit()
    for _ in range(np.finfo(float).nmant):
        if (len(arcs) * site_bytes > _BASIS_CACHE_MAX_ENTRY or
                2 * (rows.nbytes + arcs.nbytes) > _BASIS_CACHE_MAX_ENTRY or
                2 * len(rows) * (len(boxes) + 2*len(arcs)) * 8 > _BASIS_CACHE_MAX_ENTRY):
            break
        if not sparse:
            mid = lo + (hi-lo)/2
            if np.any((mid <= lo) | (mid >= hi)):
                break
            lo, hi = np.stack((lo, mid), 1).ravel(), np.stack((mid, hi), 1).ravel()
        rows = (_split_halves(q) @ rows).reshape(-1, q+1, 3)
        arcs = (_split_halves(degree) @ arcs).reshape(-1, degree+1, 2)
        if sparse:
            result = _rim_strip_caps(rows, arcs, low, high, lo, hi, abs(width))
            if result is None:
                break
            lo, hi, caps, first, stop = result
        else:
            lower = np.vstack((arcs.min(axis=1), low))
            upper = np.vstack((arcs.max(axis=1), high))
            meets = (lower[:, 1] <= hi[:, None]) & (upper[:, 1] >= lo[:, None])
            x = np.where(meets, lower[:, 0], np.inf).min(axis=1) / abs(width)
            if not np.isfinite(x).all():
                break
            ratios = (rows[:, :, 0] + np.maximum(x, 0.)[:, None]*rows[:, :, 1]) / rows[:, :, 2]
            if not np.isfinite(ratios).all():
                break
            caps = ratios.max(axis=1)
        # Only actual curve midpoints can improve the lower estimate.
        uv = arcs[::2, -1].copy()
        uv[:, 0] = normal[0] + inward*uv[:, 0]
        heights = (-1 if axis < 3 else 1) * _rim_points(e, uv[:, ::order])[:, axis % 3]
        if not np.isfinite(heights).all():
            break
        height = max(height, heights.max(initial=-np.inf))
        # Q already charges the budget. Each discarded strip remains
        # covered by the attained height plus that allowance.
        if sparse:
            n, m = _prune_rim(rows, lo, hi, caps, first, stop, arcs, height - base)
            if not n:
                return height
            rows, lo, hi, arcs = rows[:n], lo[:n], hi[:n], arcs[:m]
        else:
            keep = caps > height - base
            if not keep.any():
                return height
            rows, lo, hi = rows[keep], lo[keep], hi[keep]
            arcs = arcs[meets[keep, :len(arcs)].any(axis=0)]
    return None


def _crop_peak_gaps(e, bounds, nets, best, gaps, rim, tol, *, attained=None):
    """Tighten a signed height when only one outer row can beat it."""
    peaks = {}
    budget = tol / np.sqrt(12.)
    starts, ends, polygons = rim
    a, b = np.asarray(starts), np.roll(ends, 1, axis=0)
    # An affine function peaks on the boundary. Keep UV pairs on curved
    # edges, but allow each gap to close anywhere in its endpoint box.
    uv = np.vstack([a, b, np.c_[a[:, 0], b[:, 1]], np.c_[b[:, 0], a[:, 1]],
                    *(arcs.reshape(-1, 2) for arcs in polygons.values())])
    u = np.unique(np.clip(e.tu, *bounds[:2]))
    v = np.unique(np.clip(e.tv, *bounds[2:]))
    # An extrapolated end span reaches past the last clipped knot.
    # Measure distances in the same rectangle as the supplied nets.
    u[0], u[-1] = bounds[:2]
    v[0], v[-1] = bounds[2:]
    nu, nv = len(u)-1, len(v)-1
    weight = nets[3]
    for axis in np.flatnonzero(gaps):
        sign = -1 if axis < 3 else 1
        excess = sign * nets[axis % 3] / weight - best[axis]
        count = np.count_nonzero(excess > 0)
        if not count or not np.isfinite(excess).all():
            continue
        k, i, j = np.unravel_index(excess.argmax(), excess.shape)
        ku, kv = divmod(k, nv)
        on_u = ku*e.p+i in (0, nu*e.p)
        on_v = kv*e.q+j in (0, nv*e.q)
        if not (on_u or on_v):
            continue
        if on_u != on_v:
            if gaps[axis] <= budget:
                continue
            # Group the whole edge by tangent span, with row zero
            # outermost. All spans share the same inward coordinate.
            if on_u:
                band = slice(ku*nv, (ku+1)*nv)
                H, W = excess[band], weight[band]
                normal, tangent, points = u, v, uv
            else:
                H, W = excess[kv::nv].swapaxes(1, 2), weight[kv::nv].swapaxes(1, 2)
                normal, tangent, points, i = v, u, uv[:, ::-1], j
            if i:
                H, W, normal = H[:, ::-1], W[:, ::-1], normal[::-1]
            # Every pole above the trial must be covered, including
            # both copies of a peak at a shared knot.
            above = H[:, 0] > budget
            if count > 1 and np.count_nonzero(above) != np.count_nonzero(excess > budget):
                continue
            active = np.flatnonzero(above.any(axis=1))
            if not len(active):
                continue
            if len(active) == 1:
                # One support line can then bound the entire excess.
                t = active[0]
                Q = (H[t] - budget) * W[t]
                x = (points[:, 0] - normal[0]) / (normal[1] - normal[0])
                for direction in (1, -1):
                    a, b = tangent[t:t+2][::direction]
                    y = (points[:, 1] - a) / (b - a)
                    gaps[axis] = _edge_peak_gap(Q[:, ::direction], W[t, :, ::direction],
                                                x, y, gaps[axis], budget)
                    if gaps[axis] <= budget:
                        break
            if attained is not None and polygons and gaps[axis] > attained[axis] - best[axis] + budget:
                # As in _edge_peak_gap, the numerator is bounded by
                # Q0 + p*x*Q1 and the denominator below by W0. Carry
                # all candidates until a common attained height wins.
                Q = (H[active, :2] - budget) * W[active, :2]
                rows = np.stack((Q[:, 0], (H.shape[1]-1)*Q[:, 1], W[active, 0]), axis=-1)
                peak = _rim_peak(e, rows, normal, tangent[active], tangent[active+1],
                                 on_u, rim, axis, best[axis], attained[axis])
                if peak is not None:
                    peaks[axis] = peak
                    gaps[axis] = min(gaps[axis], peak - best[axis] + budget)
            continue
        if count != 1:
            continue
        # In local coordinates x,y directed into this span, divide
        # homogeneous excess Q by (1-x)^p (1-y)^q. Only Q00 is positive.
        # Drop all but the two adjacent terms and use x/(1-x) >= x
        # to bound the result above by Q00 + p Q10 x + q Q01 y.
        # The similarly scaled denominator is at least the corner weight.
        us = u if i == 0 else u[::-1]
        vs = v if j == 0 else v[::-1]
        x = (uv[:, 0] - us[0]) / (us[1] - us[0])
        y = (uv[:, 1] - vs[0]) / (vs[1] - vs[0])
        a_u = 1 if i == 0 else i-1
        a_v = 1 if j == 0 else j-1
        du = e.p * excess[k, a_u, j] * weight[k, a_u, j] / weight[k, i, j]
        dv = e.q * excess[k, i, a_v] * weight[k, i, a_v] / weight[k, i, j]
        cap = excess[k, i, j] + np.max(du*x + dv*y)
        if np.isfinite(cap):
            gaps[axis] = min(gaps[axis], max(0., cap))
            # The corner inequality can certify a measured peak directly.
            if attained is not None and cap <= attained[axis] - best[axis] + budget:
                peaks[axis] = attained[axis]
    return peaks


@dataclass
class _CropBounds:
    """Intervals for a kernel estimate, in the face's local frame."""
    face: object
    origin: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rim: np.ndarray | None = None
    peaks: dict[int, float] | None = None

    def estimate(self, tol, box):
        floor = self.lower
        if self.peaks:
            # Locally certified peaks raise the floor even if AddOptimal
            # misses the inset. Ordinary rim samples still need its check.
            floor = self.lower.copy()
            for axis, height in self.peaks.items():
                floor[axis] = max(floor[axis], height)
            # The midpoint minimises the worst error. Check both distances
            # after rounding, including any overshoot of a computed cap.
            # A shell can take its six extrema from six different faces.
            mid = np.minimum(self.upper, floor + (self.upper - floor) / 2)
            error = np.maximum(np.abs(mid - floor), self.upper - mid)
            if error.max() <= tol / np.sqrt(12.):
                return mid

        lo, hi = box(self.face)
        # Undo AddOptimal's padding here. _panel_size restores it once,
        # after taking maxima over neighbouring faces.
        values = np.concatenate((self.origin-lo, hi-self.origin)) - tol
        if self.rim is not None:
            # AddOptimal can stop at the last knot on a split surface.
            # Credit a measured extension only on sides where the kernel
            # covers the retained rectangle to within its own precision.
            # If it misses even that rectangle, keep the inner bound.
            np.maximum(values, self.rim, out=values, where=values + tol >= self.lower)
        return np.clip(values, floor, self.upper)


_DEFER_CROP = object()


def _bounded_crop(face, origin, best, gaps, tol, crop_box, *, rim=None, peaks=None):
    """Constrain each kernel estimate, deferring it when a neighbour may dominate."""
    if crop_box is None:
        return None
    shape = face.face if isinstance(face, _CombFace) else face
    crop = _CropBounds(shape, origin, best, best+gaps, rim, peaks)
    if crop_box is _DEFER_CROP:
        return crop
    return crop.estimate(tol, crop_box), origin, True


def _extend_end_spans(spans, left, right):
    """Extend homogeneous Bernstein nets in place, span and pole axes first."""
    # Take the right child of a de Casteljau split at -d.
    # If both ends share a span the first extension changes its width.
    if len(spans) == 1:
        right /= 1 + left
    for net, d in ((spans[0], left), (spans[-1, ::-1], right)):
        if d:
            for k in range(len(net)-1, 0, -1):
                net[:k] += d * (net[:k] - net[1:k+1])


def _rational_overhang(face, e, bounds, tol, extract, crop_box):
    """Bound a nearly full rectangle even if STEP puts a rim just outside the knots."""
    from math import expm1, log1p, sqrt

    boxes = _crop_rectangles(face, bounds, include_hulls=True)
    if boxes is None:
        return None
    inner, outer = boxes
    rows, ends = [], []
    wide = False
    for i, basis in ((0, e._Bu), (2, e._Bv)):
        t, p = basis.t, basis.k
        lo, hi = max(inner[i], t[p]), min(inner[i+1], t[-p-1])
        # Extrapolation must use the very same polynomial as the
        # restricted end span. Never extrapolate across an internal knot.
        if not (lo < hi and lo < t[p+1] and hi > t[-p-2]):
            return None
        left, right = lo - outer[i], outer[i+1] - hi
        if max(left, right) > _UV_TOL:
            # A refit can cross a support boundary and come back.
            # Do not extend this check to wide cuts inside the support.
            if outer[i] >= t[p] and outer[i+1] <= t[-p-1]:
                return None
            wide = True
        ends.append((lo, hi, min(hi, t[p+1])-lo, hi-max(lo, t[-p-2])))
        row = extract(basis, rational=True, interval=(lo, hi))
        if row is None:
            return None
        rows.append(row)

    def extensions(box):
        return [((lo-box[i])/first, (box[i+1]-hi)/last)
                for i, (lo, hi, first, last) in zip((0, 2), ends)]

    nets = _span_nets(e, *rows)
    w = nets[3]
    if not np.isfinite(nets).all() or np.any(w <= 0):
        return None
    # Clamp an outside point to the retained inner rectangle. At
    # distance d in end-span units, divide by the end basis (1+d)^p.
    # Relative to the end term, the absolute contribution of pole i
    # is bounded by binom(p,i)*(d*r)^i for adjacent weight ratio <= r.
    # The two binomial sums multiply, including at a corner.
    growth = 0.
    for axis, (left, right) in enumerate(extensions(outer), 1):
        a = np.moveaxis(w, axis, -1)
        ratio = a[..., 1:] / a[..., :-1]
        if not np.isfinite(ratio).all() or ratio.min() <= 0:
            return None
        growth += (a.shape[-1]-1) * log1p(max(left*ratio.max(), right/ratio.min()))
    if not growth < log1p(1.):
        return None
    tail = expm1(growth)
    # The denominator retains at least 1-tail. Each side of the box
    # can grow by the pole diameter times tail/(1-tail). Charge both
    # sides before spending the remaining diagonal budget on subdivision.
    padding = np.ptp(nets[:3]/w, axis=(1, 2, 3)) * (tail/(1-tail))
    budget = (tol - 2*np.linalg.norm(padding)) / sqrt(12.)
    result = _rational_extrema(e, nets, budget if budget > 0 else tol)
    if result is _KERNEL_RECTANGLE:
        return None
    best = result[0]
    if budget > 0 and not wide:
        return best, e.origin, True
    # The tail test guarantees a positive denominator on the rim. A
    # bowed pcurve need not reach its control polygon. Use its refined
    # UV enclosure for the upper bounds and its attained XYZ positions
    # for the kernel estimate. Keep the original inner rectangle test.
    rim, tight, outline = _crop_rim(face, e, best, refine=True)
    if tight is not None and all(outer[i] <= tight[i] <= lo and hi <= tight[i+1] <= outer[i+1]
                                 for i, (lo, hi, _, _) in zip((0, 2), ends)):
        outer = tight
    elif wide:
        return None
    excursion = False
    if wide:
        # Beyond classifier roundoff require a refined enclosure and
        # a curved trim. A control pole alone cannot establish a bow.
        if outline is None or not outline[2]:
            return None
        excursion = max(e.umin-outer[0], outer[1]-e.umax,
                        e.vmin-outer[2], outer[3]-e.vmax) > _UV_TOL
    strips = extensions(outer)
    peaks = None
    gaps = tol + np.tile(padding, 2)
    # Split the span-pair axis back into U and V. Only these local
    # nets change, never the extraction rows shared with other faces.
    grid = nets.reshape(4, len(rows[0]) // (e.p+1), -1, e.p+1, e.q+1)
    _extend_end_spans(np.moveaxis(grid, (1, 3), (0, 1)), *strips[0])
    _extend_end_spans(np.moveaxis(grid, (2, 4), (0, 1)), *strips[1])
    result = _rational_extrema(e, nets, tol/sqrt(12.), upper=True)
    if result is not _KERNEL_RECTANGLE and np.isfinite(result[0]).all():
        gaps = np.minimum(gaps, np.maximum(result[0] - best, 0.))
        if np.linalg.norm(gaps[:3] + gaps[3:]) <= tol:
            return best, e.origin, True
        if outline is not None:
            # A closed loop needs no gap estimate. For a curved rim
            # keep the kernel check within classifier roundoff. For a
            # distinct excursion, charge the full remaining uncertainty
            # including any numerical overshoot before using the rim.
            starts, stops, polygons = outline
            if (not polygons or excursion) and starts == stops[-1:] + stops[:-1]:
                remaining = np.abs(gaps - (rim - best))
                if np.linalg.norm(remaining[:3] + remaining[3:]) <= tol:
                    return rim, e.origin, True
            if crop_box is not None:
                peaks = _crop_peak_gaps(e, outer, nets, best, gaps, outline, tol, attained=rim)
    return _bounded_crop(face, e.origin, best, gaps, tol, crop_box, rim=rim, peaks=peaks)


def _rational_crop(face, e, bounds, rectangle, tol, extract, crop_box):
    """Resolve the crop or, when requested, constrain a kernel estimate."""
    inner = bounds
    if not rectangle:
        boxes = _crop_rectangles(face, bounds)
        if boxes is None:
            return None
        inner, bounds = boxes
        # The Bernstein nets only enclose the surface on its support.
        if not (e.umin <= bounds[0] and bounds[1] <= e.umax
                and e.vmin <= bounds[2] and bounds[3] <= e.vmax):
            return None

    def extrema(box, budget, *, upper=False):
        U = extract(e._Bu, rational=True, interval=box[:2])
        V = extract(e._Bv, rational=True, interval=box[2:])
        if U is None or V is None:
            return None
        nets = _span_nets(e, U, V)
        result = _rational_extrema(e, nets, budget, upper=upper)
        if result is _KERNEL_RECTANGLE:
            return None
        return (result[0], nets) if upper else result[0]

    budget = tol if inner == bounds else tol/2
    best = extrema(inner, budget)
    if best is None:
        return None
    if inner != bounds:
        # Compare the actual strip depth before the one-float inset
        # in _crop_rectangles. A cut exactly at tolerance is narrow.
        from math import nextafter
        from OCP.TopAbs import TopAbs_OUT
        wide = any(abs(nextafter(i, b) - b) > _UV_TOL for i, b in zip(inner, bounds))
        if wide:
            # A wide inset could land outside a concave loop. Its
            # complement extends beyond the outer rectangle.
            if _classifier(face).PerformInfinitePoint() != TopAbs_OUT:
                return None
            best, tight, rim = _crop_rim(face, e, best, refine=True)
            if tight is None or not (
                    bounds[0] <= tight[0] <= inner[0] < inner[1] <= tight[1] <= bounds[1]
                    and bounds[2] <= tight[2] <= inner[2] < inner[3] <= tight[3] <= bounds[3]):
                return None
            bounds = tight
        # The three side lengths can grow by at most the combined signed gaps.
        result = extrema(bounds, budget, upper=True)
        if result is None:
            return None
        outer, nets = result
        gaps = np.maximum(outer - best, 0.)
        uncertainty = np.linalg.norm(gaps[:3] + gaps[3:])
        if not np.isfinite(uncertainty):
            return None
        if uncertainty > tol:
            if not wide:
                # The inset test failed within classifier roundoff. Keep
                # the kernel call even if the rim closes every interval.
                if crop_box is None or _classifier(face).PerformInfinitePoint() != TopAbs_OUT:
                    return None
                best, _, rim = _crop_rim(face, e, best, refine=True)
                # Use the original outer rectangle and its matching nets.
                gaps = np.maximum(outer - best, 0.)
            if rim is not None:
                _crop_peak_gaps(e, bounds, nets, best, gaps, rim, tol)
            if wide and np.linalg.norm(gaps[:3] + gaps[3:]) <= tol:
                return best, e.origin, True
            return _bounded_crop(face, e.origin, best, gaps, tol, crop_box)
        # Within classifier roundoff keep the conservative inset test.
        if not wide and uncertainty > budget:
            best, _, _ = _crop_rim(face, e, best)
    return best, e.origin, True


def _polynomial_crop(face, e, bounds, rectangle, tol):
    """An attained rectangle and the remaining error per signed extremum."""

    # Two extrema per axis contribute to the error in the diagonal.
    budget = tol / np.sqrt(12.)
    if rectangle:
        inner = outer = bounds
    else:
        boxes = _crop_rectangles(face, bounds, include_hulls=True)
        if boxes is None:
            return None
        inner, outer = boxes
    # STEP can put a side just outside the support, even when UVBounds
    # agrees with the knots. Subdivide only the retained part inside.
    inner = (max(inner[0], e.umin), min(inner[1], e.umax),
             max(inner[2], e.vmin), min(inner[3], e.vmax))
    if not (inner[0] < inner[1] and inner[2] < inner[3]):
        return None
    growth = 1.
    for i, basis in ((0, e._Bu), (2, e._Bv)):
        t, p = basis.t, basis.k
        left, right = t[p]-outer[i], outer[i+1]-t[-p-1]
        if max(left, right) > 0:
            # Bound the derivative hull on the extrapolated end spans.
            # At distance d in span units the absolute Bernstein weights
            # sum to (1+2d)^p, also enclosing the degree p-1 derivative.
            # As in _knot_trim, stay within half a span so the
            # amplification per degree is at most two.
            first, last = t[p+1]-t[p], t[-p-1]-t[-p-2]
            if (min(first, last) <= 0 or max(left, right) > _UV_TOL
                    or left > first/2 or right > last/2):
                return None
            growth *= (1 + 2*max(left/first, right/last))**p
    # Project each retained point onto the inset. Charge the largest
    # possible loss in each direction before subdividing the inset.
    gaps = np.abs(np.subtract(outer, inner)).reshape(2, 2).max(axis=1)
    for axis, basis in enumerate((e._Bu, e._Bv)):
        if gaps[axis]:
            budget -= growth * _control_drift(e, axis, basis, gaps[axis])
    return (inner, budget) if budget > 0 else None


def _panel_extrema(face, tol, panel=None, extract=_bezier_spans, *, crop_box=None, shell=None):
    """Attained maxima of -x, -y, -z, x, y, z on a retained spline face.

    A Bezier patch's corners give an attained lower bound on its maximum
    and its control hull gives an upper bound. Split only patches that
    could still change the box. A narrow knot span gets the same guarantee
    as a wide one, without a fine UV grid. A whole rectangle can use
    its own kernel box without discarding another face's resolved peak.
    With a kernel fallback (crop_box), also resolve polynomial crops
    and constrain unresolved rational ones. Use _DEFER_CROP to return
    the latter's intervals for shell sizing. With an existing shell
    box, an oblique trim strictly inside it may return _ENCLOSED.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_BSplineSurface
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    s = BRep_Tool.Surface_s(face)
    if not isinstance(s, Geom_BSplineSurface) or s.IsUPeriodic() or s.IsVPeriodic():
        return None
    rational = s.IsURational() or s.IsVRational()
    # Bound the extraction matrices, control nets and work on long ridges.
    spans = (s.NbUKnots() - 1) * (s.NbVKnots() - 1)
    du, dv = s.UDegree(), s.VDegree()
    a, b = du + 1, dv + 1
    entries = max(max(a, b) * max(s.NbUPoles(), s.NbVPoles()) ** 2, 6 * a * b * spans)
    if entries * 8 > _BASIS_CACHE_MAX_ENTRY:
        return None
    if panel is None and not rational and crop_box is not None and face.NbChildren() == 1:
        # A failed rectangular inset can still supply the validated wire
        # and classifier for knot and oblique trims. As in a full grade,
        # share them only within this face and query each new site.
        panel = _CombFace(face, evaluator=_BSplineFace(s))
    bounds = panel.bounds if panel is not None else BRepTools.UVBounds_s(face)
    domain = s.Bounds()
    cropped = bounds != domain
    if cropped and (face.NbChildren() != 1 or (not rational and crop_box is None)):
        return None
    cells = lines = None
    rectangle = panel.rectangle if panel is not None else _uv_rectangle(face, *bounds)
    e = panel.evaluator if panel is not None else _BSplineFace(s)
    # Even when UVBounds matches the domain exactly, a refitted
    # rim can have poles a few ulps outside it.
    if rational and (cropped or not rectangle):
        if cropped and (domain[0] <= bounds[0] < bounds[1] <= domain[1]
                        and domain[2] <= bounds[2] < bounds[3] <= domain[3]):
            return _rational_crop(panel or face, e, bounds, rectangle, tol, extract, crop_box)
        if face.NbChildren() != 1 or any(abs(a-b) > _UV_TOL for a, b in zip(bounds, domain)):
            return None
        return _rational_overhang(panel or face, e, bounds, tol, extract, crop_box)
    if (cropped or not rectangle) and crop_box is not None and face.NbChildren() == 1:
        cut = _polynomial_crop(panel or face, e, bounds, rectangle, tol)
        if cut is not None:
            inner, budget = cut
            if spans == 1 and inner == domain:
                nets = e.A.transpose(2, 0, 1)[:, None]
            else:
                U = extract(e._Bu, rational=False, interval=inner[:2])
                V = extract(e._Bv, rational=False, interval=inner[2:])
                if U is None or V is None:
                    return None
                nets = _span_nets(e, U, V)
            return _polynomial_extrema(e, nets, budget, trimmed=True)
    if cropped:
        return None
    if not rectangle and (min(du, dv) < 3 or max(du, dv) > 5):
        return None
    if rectangle:
        if spans == 1:
            # With just two knots per nonperiodic axis the poles already
            # form a Bézier net. Bound interior peaks before any knot insertion.
            nets = e.A.transpose(2, 0, 1)[:, None]
            if rational:
                return _rational_extrema(e, nets, tol)
            # As for a rectangular crop, budget for both ends of each axis.
            return _polynomial_extrema(e, nets, tol / np.sqrt(12.), trimmed=False)
        U, V = extract(e._Bu, rational=rational), extract(e._Bv, rational=rational)
        if U is None or V is None:
            return _KERNEL_RECTANGLE
    else:
        trim = _knot_trim(panel or face, e, tol) if min(s.NbUKnots(), s.NbVKnots()) > 2 else None
        if trim is not None:
            cells, tol = trim
        else:
            if bounds != (0., 1., 0., 1.):
                return None
            # Bound the UV basis rows and intermediate XYZ positions.
            limit = _BASIS_CACHE_MAX_ENTRY // (8 * max(e.A.shape[0], 3*e.A.shape[1]))
            boxes = _trim_boxes(panel or face, limit, lines_only=True)
            if boxes is None or not boxes[1]:
                return None
            lines, _, gap = boxes
            if not np.any(np.all(np.abs(lines[:, 1] - lines[:, 0]) > _UV_TOL, axis=1)):
                return None
        # A knot-aligned cut admits C0 spans. An oblique rim needs
        # continuous first derivatives for both extrema tests.
        continuity = 1 if lines is not None else 0
        rows = []
        for basis in (e._Bu, e._Bv):
            t, m = np.unique(basis.t, return_counts=True)
            p = basis.k
            if m[0] != p+1 or m[-1] != p+1 or np.any(m[1:-1] > p - continuity):
                return None
            # The trim decides the continuity requirement afresh. Only
            # the two identity axes feed insertion, never the face net.
            # Bound all retained keys and matrices by one matrix budget.
            entries = (len(t)-1) * (p+1) * basis.c.shape[1]
            size = basis.t.nbytes + entries * basis.c.itemsize
            if len(t) > 2 and size * _BASIS_AXES <= _BASIS_CACHE_MAX_ENTRY:
                rows.append(_trim_span_template(basis.t.tobytes(), p))
            else:
                rows.append(_insert_spans(basis, t, m))
        U, V = rows
    nets = _span_nets(e, U, V)
    if rational:
        return _rational_extrema(e, nets, tol)
    if cells is not None:
        nets = nets[:, cells]
    if lines is not None:
        return _polygon_extrema(panel or face, e, nets, lines, gap, tol, shell=shell)
    return _polynomial_extrema(e, nets, tol, trimmed=cells is not None)


def _ridge_peak(net, tol):
    """Bound a single scalar Bézier patch by two edges along a ridge."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    def derivative(a):
        # Elevate the derivative by one degree so both partials are
        # expressed in the same tensor basis on the unit square.
        diff = np.diff(a, axis=0)
        i = np.arange(1, len(a))[:, None]
        out = np.zeros_like(a)
        out[1:] = i * diff
        out[:-1] += i[::-1] * diff
        return out

    du, dv = derivative(net), derivative(net.T).T
    if np.abs(du).max() < np.abs(dv).max():
        du, dv, net = dv, du, net.T
    i = np.abs(du).argmax()
    if not du.flat[i]:
        return None
    # Try the direction (-r, 1) perpendicular to this gradient pole.
    # Since |r| <= 1, the projected u values on v=0 and v=1 straddle
    # the starting u and differ by at most one. At least one is in
    # [0, 1]. Charge the derivative hull over at most one unit of v.
    r = dv.flat[i] / du.flat[i]
    budget = tol - np.abs(dv - r*du).max()
    if not budget > 0:
        return None
    curves = net[:, [0, -1]].T
    split = _split_halves(len(net)-1)
    peak = -np.inf
    for _ in range(np.finfo(float).nmant):
        peak = max(peak, curves[:, [0, -1]].max())
        curves = curves[curves.max(axis=1) > peak + budget]
        if not len(curves):
            return peak
        if 2 * curves.nbytes > _BASIS_CACHE_MAX_ENTRY:
            break
        curves = (curves @ split.T).reshape(-1, len(net))
    return None


def _polynomial_extrema(e, nets, tol, *, trimmed):
    """Bound polynomial patches by subdivision, keeping only attained peaks."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    roots = np.concatenate((-nets, nets))
    best = roots[:, :, ::e.p, ::e.q].max(axis=(1, 2, 3))
    upper = roots.max(axis=(2, 3))
    if not trimmed and upper.shape[1] == 1:
        for i in np.flatnonzero(upper[:, 0] > best + tol):
            peak = _ridge_peak(roots[i, 0], tol)
            if peak is not None:
                best[i], upper[i, 0] = peak, peak + tol
    # Quartering duplicates a long ridge on every round. If the children
    # outgrow the budget, keep the attained bounds but restart from the
    # original spans, bisecting across the ridge.
    # For ruled and quadratic panels start with directional bisection.
    splits = ((_bisect_nets, 2),)
    if min(e.p, e.q) >= 3:
        splits = ((_quarter_nets, 4),) + splits
    for split, branches in splits:
        axis, patch = np.where(upper > best[:, None] + tol)
        nets = roots[axis, patch]
        for _ in range(np.finfo(float).nmant):
            if not len(nets):
                return best, e.origin, trimmed
            if branches * nets.nbytes > _BASIS_CACHE_MAX_ENTRY:
                break
            kids = split(e, nets)
            axis = axis.repeat(branches)
            np.maximum.at(best, axis, kids[:, ::e.p, ::e.q].max(axis=(1, 2)))
            keep = kids.max(axis=(1, 2)) > best[axis] + tol
            axis, nets = axis[keep], kids[keep]
    return None if trimmed else _KERNEL_RECTANGLE


def _include_crops(crops, reference, best, tol, box):
    """Ask OCCT only about cuts that can still extend the shell box."""
    delta = np.array([crop.origin - reference for crop in crops])
    offsets = np.concatenate((-delta, delta), axis=1)
    reach = np.array([crop.upper for crop in crops]) + offsets
    # As in booleans.box, visit the furthest candidate first on each
    # side. One kernel evaluation settles all six sides of that face.
    pending = np.ones(len(crops), bool)
    for side in range(6):
        for i in np.argsort(-reach[:, side]):
            if reach[i, side] <= best[side]:
                break
            if pending[i]:
                bounds = crops[i].estimate(tol, box)
                best = np.maximum(best, bounds + offsets[i])
                pending[i] = False
    return best


def _rim_span_box(curve, first, last, tol, spans):
    """Add attained positions on a multi-span 3D B-spline edge."""
    from scipy.interpolate import BSpline
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    p, n = curve.Degree(), curve.NbPoles()
    if n * (p+1)**2 * 8 > _BASIS_CACHE_MAX_ENTRY:
        return
    # A whole-edge search can step over an entire short knot span.
    # Restrict to the edge range and work on each span in [0, 1].
    poles = np.array([curve.Pole(i+1).Coord() for i in range(n)])
    origin = poles[0]
    # Read individual weights. The array returned by Weights() can
    # alias storage owned by the curve in the Python bindings.
    w = np.array([curve.Weight(i+1) for i in range(n)]) if curve.IsRational() else np.ones(n)
    ctrl = np.column_stack(((poles-origin)*w[:, None], w))
    basis = BSpline(_arr(curve.KnotSequence()), ctrl, p)
    rows = _bezier_spans(basis, interval=(first, last))
    if rows is None or not np.isfinite(rows).all() or np.any(rows[:, 3] <= 0):
        return
    nets = rows.reshape(-1, p+1, 4)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for _ in range(np.finfo(float).nmant):
        # Positive weights enclose each arc in its projected hull.
        # Only its two endpoints are known to be on the curve.
        xyz = nets[:, :, :3] / nets[:, :, 3:]
        ends = xyz[:, ::p]
        lo = np.minimum(lo, ends.min(axis=(0, 1)))
        hi = np.maximum(hi, ends.max(axis=(0, 1)))
        keep = ((xyz < lo-tol) | (xyz > hi+tol)).any(axis=(1, 2))
        nets = nets[keep]
        if not len(nets) or 2 * nets.nbytes > _BASIS_CACHE_MAX_ENTRY:
            break
        nets = (_split_halves(p) @ nets).reshape(-1, p+1, 4)
    spans.Update(*(origin+lo), *(origin+hi))


def _bound_rim(face, body, rim, spans, tol):
    """Check the 3D trims of a spline face independently of its pcurves."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.Geom import Geom_BSplineCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    edges = TopExp_Explorer(face, TopAbs_EDGE)
    while edges.More():
        edge = TopoDS.Edge(edges.Current())
        edges.Next()
        curve = BRep_Tool.Curve_s(edge, 0., 0.)
        if isinstance(curve, Geom_BSplineCurve) and not curve.IsPeriodic():
            first, last = BRep_Tool.Range_s(edge)
            if curve.FirstParameter() <= first < last <= curve.LastParameter():
                # Even the kernel's coarse curve box can miss short
                # spans. Test the poles themselves, with one tolerance
                # to spare beyond the expansion of the final bounds.
                hull = Bnd_Box()
                for i in range(curve.NbPoles()):
                    hull.Add(curve.Pole(i+1))
                hull.Enlarge(2*tol)
                if body.Contains(hull.CornerMin()) and body.Contains(hull.CornerMax()):
                    continue
                if curve.NbKnots() > 2:
                    # Budget for both ends of all three dimensions.
                    _rim_span_box(curve, first, last, tol / np.sqrt(12.), spans)
        BRepBndLib.AddOptimal_s(edge, rim, False, False)


def _trim_bridge(panel, bounds, incoming, outgoing, a, b):
    """Can two UV ends connect on the surface inside their common vertex tolerance?"""
    from OCP.BRep import BRep_Tool
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopExp import TopExp

    vertex = TopExp.LastVertex_s(incoming, True)
    if vertex.IsNull() or not vertex.IsSame(TopExp.FirstVertex_s(outgoing, True)):
        return False
    centre = BRep_Tool.Pnt_s(vertex)
    tol = Precision.Confusion_s()
    # Require the actual oriented 3D edges to meet at kernel precision.
    # A STEP vertex tolerance alone can hide an open physical wire.
    for edge, last in ((incoming, True), (outgoing, False)):
        curve = BRep_Tool.Curve_s(edge, 0., 0.)
        if curve is None:
            return False
        lo, hi = BRep_Tool.Range_s(edge)
        t = hi if last != (edge.Orientation() == TopAbs_REVERSED) else lo
        if not curve.Value(t).Distance(centre) <= tol:
            return False

    lo, hi = np.reshape(bounds, (2, 2)).T
    uv = (np.array([a, b]) - lo) / (hi-lo)
    return _vertex_path(panel, uv, centre.Coord(), BRep_Tool.Tolerance_s(vertex))


def _vertex_path(panel, uv, centre, radius):
    """Certify the entire straight UV connector inside the 3D vertex ball."""
    from math import comb
    from OCP.Precision import Precision

    if not np.isfinite(uv).all():
        return False
    # Restrict to one knot cell. The envelope also checks polynomial
    # growth when a terminal span extends past the support.
    rows, active = [], []
    p, q = panel.udeg, panel.vdeg
    for (t, degree), x in zip(((panel.uknots, p), (panel.vknots, q)), uv.T):
        interior = t[degree+1:-degree-1]
        i = np.searchsorted(interior, x.min(), side="right")
        if i < len(interior) and x.max() > interior[i]:
            return False
        active.append(slice(i, i+degree+1))
        rows.append(_bernstein_weights_numpy(t, degree, np.array([i+degree]), x[:, None])[0])

    # Both axes advance at the same parameter. Products of Bernstein
    # basis functions contribute to a single coefficient of degree p+q.
    net = panel.poles[tuple(active)] - centre
    patch = np.einsum("ia,jb,abc->ijc", rows[0], rows[1], net)
    poles = np.zeros((p+q+1, 3))
    for i in range(p+1):
        for j in range(q+1):
            poles[i+j] += patch[i, j] * (comb(p, i)*comb(q, j)/comb(p+q, i+j))
    # At least one pcurve must still reach the physical corner.
    d = np.linalg.norm(poles, axis=1)
    return d.max() <= radius and min(d[0], d[-1]) <= Precision.Confusion_s()


def _trim_envelope(face, s, tol):
    """Outer XYZ limits from a polynomial face and the hull of its UV trim."""
    from OCP.TopAbs import TopAbs_OUT
    from .surfacing import Surface, _BASIS_CACHE_MAX_ENTRY

    if (face.NbChildren() != 1 or s.IsUPeriodic() or s.IsVPeriodic()
            or s.IsURational() or s.IsVRational()
            or s.NbUPoles() * s.NbVPoles() * 3 * 8 > _BASIS_CACHE_MAX_ENTRY):
        return None
    try:
        panel = Surface.from_geom(s)
    except ValueError:  # unclamped or unresolved knots after normalization
        return None

    # Subtract the affine part at the Greville sites, leaving a spline
    # in the same basis. Its pole magnitudes bound all interior peaks.
    origin = panel.poles[0, 0]
    net = panel.poles - origin
    u, v = net[-1, 0], net[0, -1]
    residual = net - panel.greville("u")[:, None, None]*u - panel.greville("v")[:, None]*v
    error = np.abs(residual).max(axis=(0, 1))
    # Only look for a discarded corner when at least one coordinate
    # is affine to kernel precision and slopes along both axes.
    if not np.any((error <= tol) & (np.abs(u) > tol) & (np.abs(v) > tol)):
        return None

    # An affine function reaches its extrema on the outline. Keep paired
    # UV coordinates: independent U and V limits can restore a cut corner.
    uv = _spline_boxes(face, _BASIS_CACHE_MAX_ENTRY // (3*8), envelope=panel)
    if uv is None or _classifier(face).PerformInfinitePoint() != TopAbs_OUT:
        return None
    lo, hi = np.reshape(s.Bounds(), (2, 2)).T
    uv = (uv-lo) / (hi-lo)
    # Absolute Bernstein weights over an extended end span sum to
    # (1+2d)^p. Limit their combined amplification to one bit.
    growth = 1.
    for i, (t, p) in enumerate(((panel.uknots, panel.udeg), (panel.vknots, panel.vdeg))):
        d = max(0., -uv[:, i].min()/t[p+1], (uv[:, i].max()-1)/(1-t[-p-2]))
        if d > .5:
            return None
        growth *= (1+2*d)**p
    if not growth <= 2.:
        return None

    pad = growth * error + tol
    xyz = uv @ np.stack((u, v))
    return origin + xyz.min(axis=0) - pad, origin + xyz.max(axis=0) + pad


def _fallback_box(shape):
    """Keep the reach of 3D spline trims when OCCT clips the face to its knots."""
    from OCP.BRep import BRep_Tool
    from OCP.Bnd import Bnd_Box
    from OCP.Geom import Geom_BSplineSurface
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from .booleans import box

    lo, hi = box(shape)
    # STEP can refit the pcurve back to the support while retaining the
    # longer 3D edge. Bound the edges independently, since even an
    # extremum between two vertices can change stripe visibility.
    tol = Precision.Confusion_s()
    body, rim, spans = Bnd_Box(), Bnd_Box(), Bnd_Box()
    splines, others = [], []
    envelope = Bnd_Box()
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face(faces.Current())
        s = BRep_Tool.Surface_s(face)
        limits = None
        if isinstance(s, Geom_BSplineSurface):
            splines.append(face)
            limits = _trim_envelope(face, s, tol)
        if limits is None:
            others.append(face)
        else:
            envelope.Update(*limits[0], *limits[1])
        faces.Next()
    # Preserve the kernel bounds of every neighbour. Check the actual
    # 3D rims against the tighter box too, since STEP can refit a pcurve.
    # A face envelope cannot account for free edges or isolated vertices.
    if (not envelope.IsVoid()
            and not TopExp_Explorer(shape, TopAbs_EDGE, TopAbs_FACE).More()
            and not TopExp_Explorer(shape, TopAbs_VERTEX, TopAbs_EDGE).More()):
        lower = np.asarray(envelope.CornerMin().Coord())
        upper = np.asarray(envelope.CornerMax().Coord())
        for face in others:
            if not (np.any(lower > lo+tol) or np.any(upper < hi-tol)):
                break
            a, b = box(face)
            lower, upper = np.minimum(lower, a), np.maximum(upper, b)
        if np.all(lower <= hi) and np.all(upper >= lo):
            lo = np.where(lower > lo+tol, lower, lo)
            hi = np.where(upper < hi-tol, upper, hi)
    body.Update(*lo, *hi)
    for face in splines:
        _bound_rim(face, body, rim, spans, tol)
    # Edge bounds already include the kernel confusion. Apply it to
    # the attained positions separately so it is counted only once.
    spans.Enlarge(tol)
    low, high = lo, hi
    for bounds in (rim, spans):
        if not bounds.IsVoid() and not bounds.IsOpen():
            low = np.minimum(low, bounds.CornerMin().Coord())
            high = np.maximum(high, bounds.CornerMax().Coord())
    # Preserve the face estimate across roundoff. The norm of the
    # added widths bounds the change in diagonal, even in a shell.
    if np.linalg.norm((lo-low) + (high-hi)) <= tol:
        return lo, hi
    return low, high


def _panel_leaves(group):
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_SHELL
    from OCP.TopoDS import TopoDS_Iterator

    groups = (TopAbs_SHELL, TopAbs_COMPOUND)
    # STEP can wrap panels in nested compounds. Accumulate locations
    # and orientations, and expose every leaf so a loose edge or
    # solid still sends the entire shape to the kernel.
    stack = [TopoDS_Iterator(group)]
    while stack:
        it = stack[-1]
        if not it.More():
            stack.pop()
            continue
        child = it.Value()
        it.Next()
        if child.ShapeType() in groups:
            stack.append(TopoDS_Iterator(child))
        else:
            yield child


def _panel_size(shape, panels=(), *, crop_box=None):
    """Bound spline panels and their neighbours, or defer to OCCT."""
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_FACE, TopAbs_SHELL
    from OCP.TopoDS import TopoDS
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # Both axes use identity coefficients. Share the extraction matrix
    # across this shape only, including the costlier repeated-knot case.
    rows = {}
    remaining = _BASIS_CACHE_MAX_ENTRY
    grouped = shape.ShapeType() in (TopAbs_SHELL, TopAbs_COMPOUND)

    def extract(basis, *, rational, interval=None):
        nonlocal remaining
        key = basis.k, basis.t.tobytes(), rational, interval
        if key in rows:
            return rows[key]
        # A shell's stripe scale needs positions across the whole
        # rectangle. No common tangent is required at a span boundary.
        matrix = _bezier_spans(basis, allow_c0=grouped, rational=rational, interval=interval)
        if matrix is not None and matrix.nbytes + basis.t.nbytes <= remaining:
            rows[key] = matrix
            remaining -= matrix.nbytes + basis.t.nbytes
        return matrix

    tol = Precision.Confusion_s()
    best = None
    other = []
    crops = []
    kernel = _DEFER_CROP if grouped and crop_box is not None else crop_box
    trimmed = unsupported = False
    faces = _panel_leaves(shape) if grouped else [shape]
    for i, f in enumerate(faces):
        if f.ShapeType() != TopAbs_FACE:
            return None
        # Topology indexes distinct faces, while the shape iterator
        # visits every use. Require the same placement and orientation.
        panel = panels[i] if i < len(panels) and panels[i].face.IsEqual(f) else None
        # Until a cut is resolved, even an enclosed trim can decide
        # whether unsupported neighbours defer the entire shape to OCCT.
        shell = (reference, best) if trimmed else None
        local = _panel_extrema(TopoDS.Face(f), tol, panel, extract, crop_box=kernel, shell=shell)
        if local is _ENCLOSED:
            continue
        if local is None or local is _KERNEL_RECTANGLE:
            unsupported |= local is None
            other.append(f)
            continue
        if isinstance(local, _CropBounds):
            # Keep the same reference even if the first face is deferred.
            if best is None:
                best, reference = np.full(6, -np.inf), local.origin
            trimmed = True
            crops.append(local)
            continue
        bounds, origin, cut = local
        trimmed |= cut
        if best is None:
            best, reference = bounds, origin
        else:
            # Combine in the first panel's frame so a distant world
            # origin cannot swamp small differences in the extrema.
            delta = origin - reference
            best = np.maximum(best, bounds + np.concatenate((-delta, delta)))
    if best is None or (unsupported and not trimmed):
        return None
    # Keep resolved cuts and short-span peaks when a neighbour uses
    # the kernel box. Its bounds already include the confusion.
    if other:
        # Let box prune neighbours whose pole hulls cannot set a bound.
        group = other[0]
        if len(other) > 1:
            from OCP.BRep import BRep_Builder
            from OCP.TopoDS import TopoDS_Compound
            builder, group = BRep_Builder(), TopoDS_Compound()
            builder.MakeCompound(group)
            for f in other:
                builder.Add(group, f)
        lo, hi = _fallback_box(group)
        best = np.maximum(best, np.concatenate((reference-lo, hi-reference)) - tol)
    if crops:
        best = _include_crops(crops, reference, best, tol, crop_box)
    # Match AddOptimal's expansion by the kernel confusion on both sides.
    return float(np.linalg.norm(best[:3] + best[3:] + 2 * tol))


def part_size(shape):
    from .booleans import box
    from .surfacequality import _as_face
    if isinstance(shape, _Inspection):
        shape, panels = shape.shape, shape.panels
    elif isinstance(shape, _CombFace):
        shape, panels = shape.face, (shape,)
    else:
        shape, panels = _as_face(shape), ()
    size = _panel_size(shape, panels, crop_box=box)
    if size is not None:
        return size
    # The pole hull of trimmed splines, or a triangulation cached by
    # rendering, should not set stripe visibility. Use the kernel box.
    lo, hi = _fallback_box(shape)
    return float(np.linalg.norm(hi - lo))


def edge_metrics(shape, samples=12, size=None, *, seams=False):
    """Per shared edge, worst over `samples` points plus internal knots,
    terminal and sparse span probes on B-spline faces: {"edge" (index as
    surfacequality.edge_continuity numbers them), "faces", "G0" (mm), "G1"
    (deg), "G2" (1/mm), "G2rel", "G2share", "G3" (1/mm^2), "stripeOffset"
    (deg, mirror), "stripeKink" (deg), "combKink" (deg), "point", "normal",
    "centre"} plus the uniform samples under "points". Returns (rows, info).
    With seams=True, as in check(), include a closed face's two uses
    of its seam as a join from the face to itself."""
    topology = _topology(shape, seams=seams)
    faces, edges, _ = topology
    size = size or part_size(shape)
    ev = _evaluators(faces, {i for *_, ids in edges for i in ids})
    return _edge_metrics(topology, samples, size, ev)


def _rational_end_gap(end, other, a, b, u, v):
    """Estimate the signed gap to a limit crossing from normalized samples."""
    # With weights r**i, the p-th root of a terminal basis is
    # 1/(1+r*z), z=s/(1-s) for inward edge fraction s. The reciprocal
    # root of the jump is then affine in z, even with unknown r.
    if v == 0 or a == other or b == other:
        return None
    za, zb = (a-end)/(other-a), (b-end)/(other-b)
    if not 0 < za < zb:
        return None
    # Extrapolate 1/u and 1/v back to z=0. A fractional drop d puts
    # the intercept at (1-d)/u. Require it to be positive and below
    # one, excluding fits with a pole between the samples and vertex.
    drop = (u-v)/v * (za/(zb-za))
    if not 1-u < drop < 1:
        return None
    crossing = za * (1 - (1-u)/drop)
    return (other-end) * (crossing/(1+crossing))


def _end_turn_probes(t, turns, lo, hi):
    """Suggest interior measurements for a visible turn near a vertex."""
    from math import copysign, radians, sin, sqrt

    # With common edge curvature, zero twist and same-sign transverse
    # curvatures a,b, the visible maximum has sin(turn) = |b-a|/|b+a|
    # if unconstrained by visibility. For constant a and a clamped
    # change b-a proportional to (1+r*z)^-p, the reciprocal sine is
    # convex in z=s/(1-s). Extrapolating a secant back to the vertex
    # can therefore predict a crossing too early. Measure close to
    # the vertex using the outermost Chebyshev node of that interval.
    limit = sin(radians(KINK_DEG))
    node = sin(np.pi / (4 * len(t)))**2
    for end, other, i, j in ((lo, hi, 0, 1), (hi, lo, -1, -2)):
        if turns[i] <= turns[j] or t[i] == t[j]:
            continue
        u, v = sin(radians(turns[i]))/limit, sin(radians(turns[j]))/limit
        gap = _rational_end_gap(end, other, float(t[i]), float(t[j]), u, v)
        if gap is not None:
            probe = end + gap * node
            if min(end, t[i]) < probe < max(end, t[i]):
                yield probe

        # At a double root of |W gamma|² = visible² the limiting light
        # direction can vary as the square root of distance along the
        # edge. Fit the turn in that coordinate too, and map its first
        # Chebyshev node back to the edge before measuring.
        # Nearly coincident knot and weight probes give no reliable slope.
        if abs(t[i] - t[j]) <= np.finfo(float).eps * (hi - lo):
            continue
        a, b = sqrt(abs(t[i] - end)), sqrt(abs(t[j] - end))
        drop = float(turns[i] - turns[j])
        margin = (KINK_DEG - float(turns[i])) * (b - a)
        if a < b and margin < drop * a:
            width = a - margin / drop
            probe = end + copysign((node * width)**2, other-end)
            if min(end, t[i]) < probe < max(end, t[i]):
                yield probe


def _cubic_stripe_peak(a, b, left, lo, hi, right, limit, tried):
    """Fraction of the middle gap at a predicted peak, or None."""
    # Sites at -a, 0, 1, 1+b. The two local parabolas share a
    # secant and differ only in the multiplier of z*(1-z).
    m = hi-lo
    u = ((lo-left)/a - m)/(1+a)
    v = (m - (right-hi)/b)/(1+b)
    if max(u, v) <= 4*(limit-max(lo, hi)):
        return None
    # Blend them linearly between the two outer sites to get the
    # interpolating cubic lo + m*z + z*(1-z)*(h-c*z).
    c = (u-v)/(1+a+b)
    h = u-a*c
    # Keep the quadratic probe. If the cubic also predicts a break
    # there, no second measurement is needed in this gap.
    if tried is not None and m*tried + tried*(1-tried)*(h-c*tried) > limit-lo:
        return None
    # Bernstein coefficients of its derivative. Require a bracketed
    # maximum. Solve in z/(1-z) without subtracting similar roots.
    d0, d1, d2 = m+h, m-c, m-h+c
    if not d0 > 0 > d2:
        return None
    root = (d1*d1 - d0*d2)**.5
    z = d0/(d0+root-d1) if d1 < 0 else (root+d1)/(root+d1-d2)
    if m*z + z*(1-z)*(h-c*z) > limit-lo:
        return z
    return None


def _interior_stripe_probes(t, values, span, limit=1., *, points=None):
    """Predict interior peaks above a jump, angle or visibility limit."""
    resolution = np.finfo(float).eps * span
    widths = np.diff(t)
    if points is not None:
        # A rational mode and a knot probe can round to adjacent floats.
        # Keep every measurement for grading and the parameter fit, but
        # use just the first of each such run for the chord fit.
        if widths.min() <= resolution:
            keep = np.r_[True, widths > resolution]
            t, values, points = t[keep], values[keep], points[keep]
            if len(t) < 3:
                return
        widths = np.hypot.reduce(np.diff(points, axis=0), axis=1)

    # With nonnegative samples, the largest possible rise above a
    # sampled peak is on a flat step opposite a drop to zero. For
    # step widths h (flat) and k (drop), it is peak*h²/(4*k*(h+k)).
    # On its middle gap the cubic is a convex blend of the two
    # flanking parabolas, so the same edge-wide bound applies.
    peak = values.max()
    if peak * widths.max() <= 4 * (limit - peak) * widths.min():
        return

    # As in _span_probes, a knot and a regular site may coincide
    # to edge precision. Keep both measurements, but don't fit a
    # slope across that gap: it can amplify roundoff into a peak.
    change = np.diff(values)
    tried = {}
    previous = None
    for i in np.flatnonzero((change[:-1] >= 0) & (change[1:] <= 0)) + 1:
        a, b, c = map(float, t[i-1:i+2])
        if min(b-a, c-b) <= resolution:
            continue
        # Scale the two gaps to sum to one. In these coordinates
        # the interpolant at offset s from b is
        # values[i] + ((L*y - R*x)*s - (L+R)*s²)/(x*y).
        if points is None:
            x, y = (b-a)/(c-a), (c-b)/(c-a)
        else:
            h, k = map(float, widths[i-1:i+1])
            if min(h, k) <= np.finfo(float).eps * (h+k):
                continue
            x, y = h/(h+k), k/(h+k)
        L, R = float(change[i-1])*y, -float(change[i])*x
        if L + R == 0:
            continue
        offset = (L*y - R*x) / (2*(L+R))
        if (L+R)*offset**2 <= (limit-float(values[i]))*x*y:
            continue
        if points is not None:
            # On a straight span with geometric weights, chord fraction
            # z and parameter fraction u satisfy z/(1-z) = r*u/(1-u).
            # Infer r at b, then invert at z=x+offset. On other spans
            # this only locates a candidate for actual measurement.
            left = (x+offset)*y*((b-a)/(c-a))
            right = (y-offset)*x*((c-b)/(c-a))
            probe = a + (c-a)*(left/(left+right))
        elif L == 0:
            # Either end of a level step can predict its midpoint.
            # Compute it from the same side so it rounds only one way.
            probe = a + (b-a)/2
        elif R == 0:
            probe = b + (c-b)/2
        else:
            probe = b + offset*(c-a)
        if a < probe < c and probe != b and probe != previous:
            if probe < b:
                tried[i-1] = 1 + offset/x
            else:
                tried[i] = offset/y
            yield probe
            previous = probe

    # A skewed peak can fall short in the parabola centred at the
    # largest sample. Try the cubic only inside a gap with
    # measurements on both flanks, never in either outer interval.
    for i in np.flatnonzero((change[:-2] >= 0) & (change[2:] <= 0)) + 1:
        p, lo, hi, q = map(float, t[i-1:i+3])
        if min(lo-p, hi-lo, q-hi) <= resolution:
            continue
        before, width, after = map(float, widths[i-1:i+2])
        if min(before, width, after) <= np.finfo(float).eps * (before+width+after):
            continue
        z = _cubic_stripe_peak(before/width, after/width, *map(float, values[i-1:i+3]),
                               limit, tried.get(i))
        if z is None:
            continue
        if points is not None:
            # Infer the fractional linear map on the middle gap
            # from each outer sample. Use the geometric mean so
            # reversing the edge gives the reciprocal ratio.
            left = (before/(before+width))*((hi-p)/(lo-p))
            right = ((width+after)/after)*((q-hi)/(q-lo))
            z = z/(z + (1-z)*(left*right)**.5)
        probe = lo + (hi-lo)*z
        if lo < probe < hi:
            yield probe


def _minimum_kink_jump():
    from math import radians, sin

    # Two visible gradients at angle theta differ by at least
    # 2*visible*sin(theta/2). At G1 only the transverse curvature
    # differs. Use the sampled jumps to screen the predictions.
    return 2 * sin(radians(KINK_DEG) / 2)


def _stripe_fit_samples(t, bound, speed, span, *operators):
    # Mode and knot probes can coincide to edge precision. Keep every
    # site for grading but use just the first of each run for fitting.
    gaps = np.diff(t)
    resolution = np.finfo(float).eps * span
    if np.any(gaps <= resolution):
        keep = np.r_[True, gaps > resolution]
        return t[keep], bound[keep], speed[keep], *(W[keep] for W in operators)
    return t, bound, speed, *operators


def _stripe_light_terms(WA, WB):
    """Coefficients of visibility times turn near the limiting principal direction."""
    from math import copysign, hypot, sqrt

    def principal(W):
        a, b, d = map(float, W)
        m = (a+d)/2
        r = copysign(hypot((a-d)/2, b), m)
        return m+r, m-r, a, b

    k, l, a, b = min(principal(WA), principal(WB), key=lambda row: abs(row[0]))
    if abs(k) <= abs(l):
        return None
    # At G1 the gradient difference is (0, jump*gamma_y). For a
    # small jump the turn is jump*|gamma_y (W gamma)_x|/|W gamma|².
    # Near the cutoff |W gamma| ≈ |k| ≈ visible. Rotate gamma from
    # the principal direction (c,s) by phi. Then gamma_y (W gamma)_x/k
    # starts at cs with slope c²-(l/k)s². Either sign of phi is
    # possible up to |sin(phi)| = sqrt(1-(visible/k)²)/sqrt(1-(l/k)²).
    jump = abs(float(WA[2])-float(WB[2]))
    cs, cc = b/(k-l), (a-l)/(k-l)
    ratio = l/k
    return jump*abs(cs), jump*abs(cc-ratio*(1-cc))/sqrt(1-ratio**2)


def _terminal_parameter(end, a, b, q0, q1, z):
    """Map z affine intervals outward from a, strictly inside the edge."""
    # Continue the same fractional linear map, stopping before a pole.
    den = q0 + z*(q0-q1)
    if den > 0:
        t = a + (a-b)*(z*q1/den)
        if min(end, a) < t < max(end, a):
            return t


def _terminal_cutoff_probe(end, first, second, limit, inset):
    # The fitted peak can be beyond the vertex. For a convex inverse
    # curvature power, the extrapolated secant is a lower bound. If
    # it crosses the cutoff, try the outer Chebyshev node of the
    # remaining interval, never the possibly singular vertex itself.
    a, q0, left = first
    b, q1, mid = second
    if mid > left >= limit:
        z = (left-limit)/(mid-left)
        crossing = _terminal_parameter(end, a, b, q0, q1, z) if z else a
        if crossing is not None:
            probe = end + inset*(crossing-end)
            if min(end, a) < probe < max(end, a):
                yield probe


def _affine_stripe_probes(t, bound, speed, visible, span, *, operators=(), turns=None, ends=None):
    """Locate curvature peaks and optionally collect nearby turn probes."""
    from math import hypot, sqrt

    # For z = a*x²/2, K = |a|/(1+a²*x²)^(3/2). Thus K^(-2/3)
    # is quadratic in x and K^(1/3) ds is proportional to |dx|.
    # If x is fractional linear in t, its increment on a gap is
    # exactly the gap times the geometric mean of its end speeds.
    eps = np.finfo(float).eps
    t, bound, speed, *operators = _stripe_fit_samples(t, bound, speed, span, *operators)
    if len(t) < 3:
        return

    # A sampled maximum at either end can still put the vertex
    # inside the first or last gap. Only extend a terminal triple
    # when the caller supplies the actual edge limits.
    peaks = (bound[:-2] <= bound[1:-1]) & (bound[1:-1] >= bound[2:])
    peaks[0] |= bound[0] > bound[1]
    peaks[-1] |= bound[-1] > bound[-2]
    for i in np.flatnonzero(peaks) + 1:
        a, b, c = map(float, t[i-1:i+2])
        k = tuple(map(float, bound[i-1:i+2]))
        v = tuple(map(float, speed[i-1:i+2]))
        if min(k) <= 0 or min(v) <= 0:
            continue
        q0, q1, q2 = (sqrt(s) * r**(1/6) for s, r in zip(v, k))
        # Cancel the common q1 and normalize both widths together.
        h, w = (b-a)/(c-a)*q0, (c-b)/(c-a)*q2
        if min(h, w) <= eps * (h+w):
            continue
        x, y = h/(h+w), w/(h+w)
        scale = min(*k, visible)
        left, mid, right, limit = ((scale/z)**(2/3) for z in (*k, visible))
        L, R = (left-mid)*y, (right-mid)*x
        if L+R <= 0:
            continue
        offset = (L*y - R*x) / (2*(L+R))
        minimum = mid - (L+R)*offset**2/(x*y)
        first_gap = ends is not None and i == 1 and a-ends[0] > eps*span
        last_gap = ends is not None and i == len(t)-2 and ends[1]-c > eps*span
        if first_gap:
            yield from _terminal_cutoff_probe(ends[0], (a, q0, left), (b, q1, mid), limit, ends[2])
        if last_gap:
            yield from _terminal_cutoff_probe(ends[1], (c, q2, right), (b, q1, mid), limit, ends[2])
        if not 0 < minimum < limit:
            continue
        # The curvature peak itself can be beyond the edge while
        # the strongest turn is back inside the sampled triple.
        if offset <= -x and not first_gap:
            continue
        if offset >= y and not last_gap:
            continue

        def parameter(z):
            # Invert within either gap of the triple. A turn peak
            # can lie across the middle sample from the vertex.
            if z < -x and first_gap:
                return _terminal_parameter(ends[0], a, b, q0, q1, -z/x-1)
            if z > y and last_gap:
                return _terminal_parameter(ends[1], c, b, q2, q1, z/y-1)
            if z < 0:
                lo, hi, left, right = a, b, (x+z)*q1, -z*q0
            else:
                lo, hi, left, right = b, c, z*q2, (y-z)*q1
            if left > 0 and right > 0:
                probe = lo + (hi-lo)*(left/(left+right))
                if lo < probe < hi:
                    return probe

        vertex = parameter(offset)
        if vertex is not None:
            yield vertex
        if not operators or turns is None:
            continue
        A, B = operators
        first = _stripe_light_terms(A[i-1], B[i-1])
        last = _stripe_light_terms(A[i+1], B[i+1])
        if first is None or last is None:
            continue
        # In units of the fitted half-width, approximate the visible
        # light cone by h*sqrt(1-u²). Linearize the two coefficients
        # across the triple. Keep their slopes at u=0 and the circular
        # term, giving slope*u + height*sqrt(1-u²).
        width = sqrt((limit-minimum)*x*y/(L+R))
        h = sqrt(1-(minimum/limit)**3)
        slope = width*((last[0]-first[0]) + h*(last[1]-first[1]))
        height = h*((y-offset)*first[1] + (x+offset)*last[1])
        if slope and height > 0:
            shift = width*(slope/hypot(slope, height))
            probe = parameter(offset + shift)
            if probe is not None and probe != vertex:
                turns.append(probe)


def _distance_probes(t, speed, i, fractions):
    """Invert distance fractions assuming a fractional linear edge map."""
    from math import sqrt

    # The speed ratio is the square of the weight ratio.
    sa, sb = sqrt(speed[i]), sqrt(speed[i+1])
    for z in fractions:
        left, right = z * sb, (1-z) * sa
        if left > 0 and right > 0:
            probe = t[i] + (t[i+1] - t[i]) * (left / (left + right))
            if t[i] < probe < t[i+1]:
                yield probe


def _visibility_window_probes(t, bound, speed, visible, degree, peaks):
    """Sample either shoulder of a predicted peak up to the visibility cutoff."""
    from numpy.polynomial.polynomial import polyfit, polyval
    from scipy.optimize import brentq

    # The same gap can have several peak estimates. Fit the bound
    # once in distance. Use at least degree+1 sites if available,
    # rounding up to take equal numbers on each side of the gap.
    gaps = {}
    for peak in peaks:
        if t[0] < peak < t[-1]:
            gaps.setdefault(np.searchsorted(t, peak) - 1, []).append(peak)
    n = min(2*(degree//2 + 1), len(t))
    count, inset = _span_rule(degree)
    fractions = [inset, *(k/(count+1) for k in range(1, count+1))]
    for i, probes in gaps.items():
        start = min(max(0, i+1-n//2), len(t)-n)
        part = slice(start, start+n)
        # As for the affine probe, integrate speed by geometric means.
        q = np.sqrt(speed[part])
        lengths = np.diff(t[part])*q[:-1]*q[1:]
        total = lengths.sum()
        if lengths.min() <= np.finfo(float).eps * total:
            continue
        x = 2*(np.r_[0., np.cumsum(lengths)]/total) - 1
        j = i-start
        lo, hi = x[j:j+2]
        try:
            coeff, info = polyfit(x, bound[part]-visible, n-1, full=True)
        except np.linalg.LinAlgError:
            continue
        if info[1] < n:
            continue

        def margin(z):
            return polyval(z, coeff)

        # Use the highest predicted site as the common bracket end.
        # Keep both original sites as limits, even for a partly visible gap.
        probes = np.asarray(probes)
        left = (probes-t[i])*q[j]
        right = (t[i+1]-probes)*q[j+1]
        peak = max(lo + (hi-lo)*left/(left+right), key=margin)
        if not lo < peak < hi or margin(peak) <= 0:
            continue
        for end in (lo, hi):
            if margin(end) < 0:
                end = brentq(margin, *sorted((end, peak)), xtol=np.finfo(float).eps)
            # A limiting light can turn rapidly close to the cutoff.
            # Include the outer Chebyshev node as well as uniform sites.
            sites = ((end-lo + (peak-end)*z)/(hi-lo) for z in fractions)
            yield from _distance_probes(t, speed, i, sites)


def _visibility_peak_probes(t, bound, visible, span, points, speed, degree, operators=(), ends=None):
    """Fit curvature through the cutoff where the turn drops to zero."""
    peaks = list(_interior_stripe_probes(t, bound, span, visible))
    if points is not None:
        peaks.extend(_interior_stripe_probes(t, bound, span, visible, points=points))
    # Turn estimates are extra measurements only. They must not
    # displace the curvature peaks used to bracket the cutoff.
    turns = []
    if speed is not None:
        if ends is not None:
            ends = (*ends, _span_rule(degree)[1])
        peaks.extend(_affine_stripe_probes(t, bound, speed, visible, span,
                                           operators=operators, turns=turns, ends=ends))
    yield from peaks
    yield from turns

    if speed is None or degree is None or (not peaks and ends is None):
        return
    t, bound, speed, *operators = _stripe_fit_samples(t, bound, speed, span, *operators)
    if len(t) < 3:
        return
    if peaks:
        yield from _visibility_window_probes(t, bound, speed, visible, degree, peaks)

    # On a long terminal gap the transverse curvature can overtake
    # the normal curvature along the edge. The spectral radius then
    # mixes two profiles. Fit the edge curvature itself as well,
    # keeping the original visibility brackets intact.
    if ends is not None and operators:
        def switches(W):
            along = abs(W[0, 0]) > abs(W[0, 2])
            return along != (abs(W[1, 0]) > abs(W[1, 2])) or along != (abs(W[2, 0]) > abs(W[2, 2]))

        lo, hi, inset = ends
        triples = ((slice(3), (lo, t[2], inset)), (slice(-3, None), (t[-3], hi, inset)))
        if len(t) == 3:
            triples = ((slice(3), ends),)
        for part, limits in triples:
            A, B = (W[part] for W in operators)
            if switches(A) or switches(B):
                axial = np.minimum(np.abs(A[:, 0]), np.abs(B[:, 0]))
                yield from _affine_stripe_probes(t[part], axial, speed[part], visible, span, ends=limits)


def _hidden_stripe_probes(t, operators, visible, span, points, speed=None, *, degree=None, ends=None):
    """Look for a stripe hidden at every sample."""
    def radius(W):
        # Largest absolute principal curvature, i.e. max |W gamma|.
        a, b, d = W.T
        return np.abs((a + d) / 2) + np.hypot((a - d) / 2, b)

    # Both gradients must reach the cutoff for the same light.
    # Their separate maxima only bound that common visibility.
    operators = tuple(operators)
    left, right = map(radius, operators)
    bound = np.minimum(left, right)
    if bound.max() <= visible:
        yield from _visibility_peak_probes(t, bound, visible, span, points, speed, degree, operators, ends)


def _visibility_probes(t, jumps, operators, speed, visible, *, degree=None, turns=None,
                       span=None, points=None, ends=None):
    """Locate changes in which light directions can show a stripe."""

    eligible = np.maximum(jumps[:-1], jumps[1:]) > _minimum_kink_jump()
    if not eligible.any():
        return
    cuts = {}
    radii = []
    operators = tuple(operators)
    for W in operators:
        # The extrema of |W gamma| over unit directions are the
        # magnitudes of the principal curvatures. Keep their signs:
        # a single interval can cross both -visible and +visible.
        a, b, d = W.T
        mean = (a + d) / 2
        radius = np.hypot((a - d) / 2, b)
        radii.append(np.abs(mean) + radius)
        for k in (mean - radius, mean + radius):
            lo = np.minimum(k[:-1], k[1:])
            hi = np.maximum(k[:-1], k[1:])
            for limit in (-visible, visible):
                for i in np.flatnonzero(eligible & (lo <= limit) & (hi >= limit) & (lo < hi)):
                    # A crossing right at a sample still borders a gap.
                    events = cuts.setdefault(i, set())
                    z = (limit - k[i]) / (k[i+1] - k[i])
                    if 0 < z < 1:
                        events.add(z)

    if not cuts:
        return
    if turns is not None:
        # A sampled maximum next to a crossing can peak in either
        # adjacent gap. Extend once, only across that shared sample.
        for i in list(cuts):
            for j, other in ((i, i-1), (i+1, i+1)):
                if 0 < j < len(t)-1 and eligible[other] and turns[j-1] <= turns[j] >= turns[j+1]:
                    cuts.setdefault(other, set())

    if span is not None and len(t) >= 3 and len(radii) == 2:
        # Linear crossings can bracket only a sliver of the visible
        # interval. Measure the curvature peak too. A varying jump
        # can shift the strongest turn within its gap, so include
        # that gap in the span rule without moving any earlier cuts.
        bound = np.minimum(*radii)
        if bound.min() <= visible < bound.max():
            for probe in _visibility_peak_probes(t, bound, visible, span, points, speed, degree, operators, ends):
                if probe < t[0] or probe > t[-1]:
                    if eligible[0 if probe < t[0] else -1]:
                        yield probe
                    continue
                i = np.searchsorted(t, probe) - 1
                if eligible[i]:
                    yield probe
                    cuts.setdefault(i, set())

    count = _span_rule(degree)[0] if degree is not None else 0
    for i, events in cuts.items():
        # The limiting light can keep turning past a crossing. Treat
        # the cuts as knots and sample each open piece in distance.
        fractions = sorted(events)
        if count:
            bounds = [0., *fractions, 1.]
            for a, b in zip(bounds, bounds[1:]):
                fractions.extend(a + (b-a)*j/(count+1) for j in range(1, count+1))
        yield from _distance_probes(t, speed, i, fractions)


def _stripe_rechecks(S, ev, params, jump, kink, points, operators, speed, visible, locations):
    """Predict possible stripe limit crossings, never a grade."""
    from OCP.BRep import BRep_Tool

    for r, (_, edge, _, _, ids) in enumerate(S["edges"]):
        sites = slice(S["offsets"][r], S["offsets"][r+1])
        values, angles = jump[sites], kink[sites]
        peak_jump = jump[locations["stripeJump"][r]]
        if len(values) < 2 or peak_jump > 1:
            continue
        peak_angle = kink[locations["stripeKink"][r]]
        check_angle = 0 < peak_angle <= KINK_DEG
        if not check_angle and not values.any():
            continue
        # A native plane has zero normal curvature in every direction.
        # Only the adjoining spline sets the jump profile in that case.
        sides = [ev[i] for i in ids]
        sides = [e for e in sides if not (isinstance(e, _ElementaryFace) and e.radius is None)]
        if not sides or not all(isinstance(e, _BSplineFace) for e in sides):
            continue
        # Use the larger degree as in _span_probes. Actual normal
        # curvature need not follow either end-basis model.
        p = max(max(e.p, e.q) for e in sides)
        rational = any(e.rational for e in sides)
        t = params[r]
        order = np.argsort(t)
        extra = []
        lo, hi = BRep_Tool.Range_s(edge)
        for end, other, (i, j) in ((lo, hi, order[:2]), (hi, lo, order[-2:][::-1])):
            if values[i] <= values[j] or t[i] == t[j]:
                continue
            u, v = float(values[i])**(1/p), float(values[j])**(1/p)
            if u <= v:
                continue
            if rational:
                gap = _rational_end_gap(end, other, float(t[i]), float(t[j]), u, v)
                if gap is None:
                    continue
            else:
                # For a polynomial end basis the root itself is linear.
                fraction = (1-u) / (u-v)
                gap = (t[i]-end) - fraction*(t[j]-t[i])
            # Bisect in edge units, staying strictly inside after rounding.
            probe = end + gap/2
            if min(end, t[i]) < probe < max(end, t[i]):
                extra.append(probe)
        ordered, jumps = t[order], values[order]
        extra.extend(_interior_stripe_probes(ordered, jumps, hi-lo))
        xyz = points[sites][order] if rational and len(t) >= 3 else None
        if xyz is not None:
            extra.extend(_interior_stripe_probes(ordered, jumps, hi-lo, points=xyz))
        # A visible stripe can turn too sharply even when the curvature
        # jump is small. Keep both predictions if their peaks differ.
        if check_angle:
            turns = angles[order]
            extra.extend(_interior_stripe_probes(ordered, turns, hi-lo, KINK_DEG))
            if xyz is not None:
                extra.extend(_interior_stripe_probes(ordered, turns, hi-lo, KINK_DEG, points=xyz))
            extra.extend(_end_turn_probes(ordered, turns, lo, hi))
            # Every site borders a gap. If the largest jump cannot qualify
            # either endpoint, no gap enters the visibility search.
            if peak_jump > _minimum_kink_jump():
                ordered_ops = (W[sites][order] for W in operators)
                extra.extend(_visibility_probes(ordered, jumps, ordered_ops, speed[sites][order], visible,
                                                degree=p, turns=turns, span=hi-lo, points=xyz,
                                                ends=(lo, hi)))
        elif peak_angle == 0 and len(sides) == 2 and len(t) >= 3 and peak_jump > _minimum_kink_jump():
            ordered_ops = (W[sites][order] for W in operators)
            extra.extend(_hidden_stripe_probes(ordered, ordered_ops, visible, hi-lo, xyz,
                                               speed[sites][order], degree=p, ends=(lo, hi)))
        if extra:
            yield r, np.concatenate((t, list(dict.fromkeys(extra))))


def _edge_metrics(topology, samples, size, ev, *, inspection=None):
    faces, edges, nopen = topology
    if not edges:
        return [], {"faces": faces, "open": nopen, "size": size, "evalFaces": 0}
    params = _edge_parameters(edges, samples, ev, inspection=inspection)
    S = _edge_samples(topology, samples, ev, params=params)
    rows, info, retry = _measure_edges(S, size, ev, params=params)
    if retry:
        # Revisit only the affected joins, keeping their old sites
        # and the comb reference of the entire original network.
        subset = faces, [edges[i] for i in retry], nopen
        refined = _edge_samples(subset, samples, ev, params=list(retry.values()))
        updated, _, _ = _measure_edges(refined, size, ev, info["kref"])
        for i, row in zip(retry, updated):
            rows[i] = row
    return rows, info


@njit(cache=True, error_model="numpy")
def _edge_frame(su, sv, bu, bv, pa, pb, duv, sgn):
    """Both oriented normals, edge tangent and continuity inputs in one pass."""
    nA, nB, T = np.empty_like(su), np.empty_like(su), np.empty_like(su)
    speed, gap, sine, cosine = np.empty((4, len(su)))
    for i in range(len(su)):
        a, b = _cross3(su[i], sv[i]), _cross3(bu[i], bv[i])
        la, lb = np.sqrt(_dot3(a, a)), np.sqrt(_dot3(b, b))
        dx = pa[i, 0] - pb[i, 0], pa[i, 1] - pb[i, 1], pa[i, 2] - pb[i, 2]
        gap[i] = np.sqrt(_dot3(dx, dx))
        for k in range(3):
            nA[i, k] = a[k] / max(la, 1e-300) * sgn[i, 0]
            nB[i, k] = b[k] / max(lb, 1e-300) * sgn[i, 1]
            T[i, k] = su[i, k]*duv[i, 0] + sv[i, k]*duv[i, 1]
        speed[i] = np.sqrt(_dot3(T[i], T[i]))
        if not (np.isfinite(la) and np.isfinite(lb) and np.isfinite(speed[i]) and np.isfinite(gap[i])):
            return None
        dot = _dot3(nA[i], nB[i])
        for k in range(3):
            T[i, k] /= max(speed[i], 1e-300)
            if dot < 0:
                nB[i, k] = -nB[i, k]
        cross = _cross3(nA[i], nB[i])
        sine[i], cosine[i] = np.sqrt(_dot3(cross, cross)), abs(dot)
        if not (np.isfinite(sine[i]) and np.isfinite(cosine[i])):
            return None
    return nA, nB, T, speed, gap, sine, cosine


@njit(cache=True)
def _edge_peak_sites(offsets, fields):
    """Validate in report order and locate each edge's first maximum."""
    sites = np.empty((len(fields), len(offsets) - 1), np.intp)
    for j, values in enumerate(fields):
        for r in range(len(offsets) - 1):
            start, stop = offsets[r], offsets[r + 1]
            if start == stop:
                raise ValueError("No samples on an edge")
            peak, best = values[start], start
            for i in range(start, stop):
                if not np.isfinite(values[i]):
                    return sites, j, r
                if values[i] > peak:
                    peak, best = values[i], i
            sites[j, r] = best
    return sites, -1, -1


def _edge_locations(offsets, edges, fields):
    # Packed face derivatives give homogeneous double arrays. Keep NumPy
    # reductions without JIT or if e.g. an extended-precision size promotes
    # just the jump and comb fields.
    packed = hasattr(_edge_peak_sites, "py_func")
    for name, values in fields.items():
        if values.ndim != 1 or len(values) != offsets[-1]:
            raise ValueError(f"Expected one {name} value per edge sample")
        packed = packed and values.dtype == np.float64 and values.flags.c_contiguous
    if packed:
        sites, bad, edge = _edge_peak_sites(offsets, tuple(fields.values()))
        if bad >= 0:
            raise ValueError(f"Non-finite {tuple(fields)[bad]} at edge {edges[edge][0]}")
        return dict(zip(fields, sites))

    locations = {}
    for name, values in fields.items():
        invalid = np.flatnonzero(~np.isfinite(values))
        if invalid.size:
            edge = edges[np.searchsorted(offsets, invalid[0], side="right") - 1][0]
            raise ValueError(f"Non-finite {name} at edge {edge}")
        locations[name] = [a + np.argmax(values[a:b]) for a, b in zip(offsets, offsets[1:])]
    return locations


def _rounded_away(S, DA, DB, faces, g2, visible):
    """The sites where a face has run out to a point and the jump in curvature read there is no more than its own last digits, as a mask,
    or None. A blend that turns round an outer corner comes to a point where its legs run out, and a curvature across it is a
    second derivative over its width there squared: 1e-12 mm off a desk hub's tips controls right to 4 units in the last place read as 1e11
    stripes. Only what those digits alone can make (20 of them, a quintic's second difference, at the part's size) is left out, where that hides
    a stripe; a larger jump counts, as does every other site, and an edge with no other keeps them all."""
    from OCP.BRepTools import BRepTools
    out, wide = None, {}
    for D, side in ((DA, 0), (DB, -1)):
        su, sv = D[1, 0], D[0, 1]
        least = np.linalg.norm(np.cross(su, sv), axis=1) / np.maximum(np.maximum(np.linalg.norm(su, axis=1), np.linalg.norm(sv, axis=1)), 1e-300)
        for i in np.flatnonzero(least < 1e-4):
            f = S["edges"][int(np.searchsorted(S["offsets"], i, side="right") - 1)][4][side]
            if f not in wide:
                a, b, c, d = BRepTools.UVBounds_s(getattr(faces[f], "face", faces[f]))
                wide[f] = max(b - a, d - c)
            digits = 20 * np.finfo(float).eps * np.abs(D[0, 0][i]).max() / max(least[i] * wide[f], 1e-150) ** 2
            if digits > visible and g2[i] <= digits:
                out = np.zeros(len(su), bool) if out is None else out
                out[i] = True
    for a, b in zip(S["offsets"], S["offsets"][1:]) if out is not None else []:
        if out[a:b].all():
            out[a:b] = False
    return out


def _measure_edges(S, size, ev, kref=None, *, params=None):
    faces, edges = S["faces"], S["edges"]
    DA, DB = _derivs_for(S, ev, 0), _derivs_for(S, ev, 1)
    # _derivs_for packs both sides into contiguous XYZ rows. Keep
    # exceptional arithmetic and strict error handling in NumPy.
    frame = None
    errors = np.geterr()
    if (hasattr(_edge_frame, "py_func") and errors["under"] == "ignore"
            and set(errors.values()) <= {"warn", "ignore"}):
        frame = _edge_frame(DA[1, 0], DA[0, 1], DB[1, 0], DB[0, 1],
                            DA[0, 0], DB[0, 0], S["DUV"], S["sgn"])
    if frame is None:
        nA = _unit(np.cross(DA[(1, 0)], DA[(0, 1)])) * S["sgn"][:, :1]
        nB = _unit(np.cross(DB[(1, 0)], DB[(0, 1)])) * S["sgn"][:, 1:]
        flip = _dot(nA, nB) < 0
        nB = np.where(flip[:, None], -nB, nB)
        tangent = DA[(1, 0)] * S["DUV"][:, :1] + DA[(0, 1)] * S["DUV"][:, 1:]
        speed = np.linalg.norm(tangent, axis=1)
        T = tangent / np.maximum(speed[:, None], 1e-300)
    else:
        nA, nB, T, speed, g0, sine, cosine = frame
    a, b = local(DA, nA, T), local(DB, nB, T)
    # With no normal or projected tangent, d = n x T vanishes. Both
    # atan2(0, 0) and the curvature along d would then read as zero.
    singular = np.flatnonzero((_dot(a["d"], a["d"]) == 0) | (_dot(b["d"], b["d"]) == 0))
    if singular.size:
        edge = edges[np.searchsorted(S["offsets"], singular[0], side="right") - 1][0]
        raise ValueError(f"Singular cross-section at edge {edge}")
    if frame is None:
        # Diagnose singular sections before any gap or angle overflow.
        g0 = np.linalg.norm(DA[0, 0] - DB[0, 0], axis=1)
        sine, cosine = np.linalg.norm(np.cross(nA, nB), axis=1), np.abs(_dot(nA, nB))
    g1 = np.degrees(np.arctan2(sine, cosine))
    ka, kb = a["dd"], b["dd"]
    g2 = np.abs(ka - kb)
    g2rel = g2 / np.maximum(np.abs(ka) + np.abs(kb), 1e-300)
    g2rel = np.where(g2 < 1e-12, 0.0, g2rel)
    share = g2 / np.maximum(np.maximum(np.abs(ka), np.abs(kb)), 1e-9)
    g3 = np.abs(a["k3"] - b["k3"])
    WA = np.stack([a["TT"], a["Td"], a["dd"]], -1)
    WB = np.stack([b["TT"], b["Td"], b["dd"]], -1)
    visible = STRIPE_PITCH / size
    kink = stripe_kink(WA, WB, visible)
    # Local probes must not change the comb reference or the join centre.
    if kref is None:
        kref = max(float(np.percentile(np.maximum(np.abs(ka), np.abs(kb))[S["regular"]], 99)), 1e-12)
    # The comb tangents are (1, scale * k'). Subtract their signed
    # inclinations so opposite slopes can meet at more than 90 degrees.
    scale = COMB_HEIGHT * size / kref
    combk = np.degrees(np.abs(np.arctan(scale * a["k3"]) - np.arctan(scale * b["k3"])))
    jump = g2 * size / STRIPE_PITCH
    if (point := _rounded_away(S, DA, DB, faces, g2, visible)) is not None:
        for values in (g2, g2rel, share, g3, kink, combk, jump):
            values[point] = 0.0
    fields = {"G0": g0, "G1": g1, "G2": g2, "G2rel": g2rel, "G2share": share, "G3": g3,
              "stripeKink": kink, "stripeJump": jump, "combKink": combk}
    locations = _edge_locations(S["offsets"], edges, fields)
    P = DA[0, 0]
    retry = {}
    if params is not None:
        retry = dict(_stripe_rechecks(S, ev, params, jump, kink, P, (WA, WB), speed, visible, locations))

    # Retries replace the entire row, including its original sites.
    # The jump marker follows G2 even if scaling to stripe units ties.
    rows = [None] * len(edges)
    sm = S["samples"]
    for r, (idx, _, _, _, ids) in enumerate(edges):
        if r in retry:
            continue
        start = S["offsets"][r]
        regular = slice(start, start + sm)
        pts = P[regular]
        nm = nA[regular].mean(0)

        def peak(name):
            return float(fields[name][locations[name][r]])

        marks = [locations[k][r] for k in ("G1", "G0", "stripeKink", "G2", "combKink")]
        point, gap, turn, change, comb = np.round(P[marks], 2).tolist()
        angle = peak("G1")
        rows[r] = {"edge": idx, "faces": sorted(ids), "G0": peak("G0"), "G1": angle,
                   "G2": peak("G2"), "G2rel": peak("G2rel"), "G2share": peak("G2share"),
                   "G3": peak("G3"), "stripeOffset": 2.0 * angle, "stripeKink": peak("stripeKink"),
                   "stripeJump": peak("stripeJump"), "combKink": peak("combKink"),
                   "point": point, "centre": pts.mean(0).tolist(),
                   "normal": (nm / max(np.linalg.norm(nm), 1e-30)).tolist(), "points": pts,
                   "pointGap": gap, "pointKink": turn, "pointJump": change, "pointComb": comb}
    return rows, {"faces": faces, "open": S["open"], "size": size, "evalFaces": len(ev), "kref": kref}, retry


# ---- faces: the comb of every iso-curve -------------------------------------

def _comb_normal(area):
    length = np.sqrt(_dot(area, area))[:, None]
    length[length == 0] = 1.0           # a zero-speed iso-curve is masked below
    return area / length, length


def _comb_frame(D, tag, grid, width, shared, *, derivative=True):
    """Unit normal and its derivative along a. b spans the other direction.

    Where a whole boundary collapses to a pole, Sb vanishes. On a
    meridian at signed distance h in parameter a from that boundary,
    Sa x Sb = h Sa x Sab + h^2 (Saa x Sab + Sa x Saab / 2) + O(h^3).
    Divide by |h| before normalizing. The sign reverses at the high end.
    Only substitute this limit when the whole b tangent field vanishes
    to the geometry kernel's resolution over the parameter span.
    """
    from OCP.Precision import Precision

    if tag == "u":
        Sa, Sb, Saa = D[1, 0], D[0, 1], D[2, 0]
        ends, sign = (slice(0, grid), slice(-grid, None)), 1
    else:
        Sa, Sb, Saa = D[0, 1], D[1, 0], D[0, 2]
        ends, sign = (slice(0, None, grid), slice(grid - 1, None, grid)), -1
    Sab = D[1, 1]
    n, length = shared
    if derivative:
        dN = sign * (np.cross(Saa, Sb) + np.cross(Sa, Sab))
    for side, idx in zip((1, -1), ends):
        if np.max(_dot(Sb[idx], Sb[idx])) * width ** 2 <= Precision.Confusion_s() ** 2:
            # The limiting normal belongs only to this meridian. The
            # collapsed parallel still needs the unmodified grid.
            if n is shared[0]:
                n, length = n.copy(), length.copy()
            n[idx], length[idx] = _comb_normal(side * sign * np.cross(Sa[idx], Sab[idx]))
            if derivative:
                Saab = D[2, 1] if tag == "u" else D[1, 2]
                dN[idx] = side * sign * (np.cross(Saa[idx], Sab[idx]) + 0.5 * np.cross(Sa[idx], Saab[idx]))
    if not derivative:
        return n, None
    return n, (dN - n * _dot(n, dN)[:, None]) / length


def _comb_stations(panel, floor=MIN_STATIONS, per_span=SPAN_STATIONS):
    """Station parameters (us, vs), as many in each, that read every wave a face can hold.

    A spline bends no finer than its knots, so each knot span inside the
    trim gets `per_span` equal steps (its degree, if higher), and more
    where the span is long, down to the even pitch of `floor` stations.
    Checked on 240 single-patch sheets with a random local ripple (periods
    of 2 to 6 spans, degrees 3 and 5), judged by 12 stations per span: a
    fixed 12 across the face missed 57 of the 222 over the limit, this
    missed none. Stations follow the spans because sizing an even grid by
    the shortest one took 2497 per axis on a skin refined at its star
    points. A surface with no knots of its own to read (a revolved or
    offset one) takes OpenCascade's smooth intervals as its spans.
    """
    from OCP.GeomAbs import GeomAbs_CN
    floor, e = max(int(floor), MIN_STATIONS), panel.evaluator
    u0, u1, v0, v1 = panel.bounds
    axes = ((), 1, u0, u1), ((), 1, v0, v1)
    if isinstance(e, _BSplineFace):
        axes = (e.tu, e.p, u0, u1), (e.tv, e.q, v0, v1)
    elif isinstance(e, _AdaptorFace):
        axes = ((np.linspace(u0, u1, e.ad.NbUIntervals(GeomAbs_CN) + 1), 1, u0, u1),
                (np.linspace(v0, v1, e.ad.NbVIntervals(GeomAbs_CN) + 1), 1, v0, v1))
    steps = []
    most = floor - 1
    for axis, (knots, degree, lo, hi) in enumerate(axes):
        # Knot sequences and adaptor intervals are already sorted.
        # Filter to the trim before merging repeats and close neighbours.
        knots = np.asarray(knots, float)
        if isinstance(e, _BSplineFace) and e.wrap is not None and e.wrap[axis] is not None:
            # The extra end knots support basis evaluation only. A pcurve
            # can extend farther or lie entirely in another period.
            if lo < knots[degree] or hi > knots[-degree-1]:
                knots = _periodic_knots(knots[degree+1:-degree-1], e.wrap[axis], lo, hi)
        gap = 1e-9 * (hi - lo)
        inner = knots[knots.searchsorted(lo + gap, side="right"):knots.searchsorted(hi - gap)]
        if not len(inner):
            steps.append(((lo, hi), None))
            continue
        ends = np.concatenate(([lo, inner[0]], inner[1:][np.diff(inner) > gap], [hi]))
        least = max(per_span, int(degree))
        n = np.maximum(least, np.ceil(np.diff(ends) / (hi - lo) * (floor - 1) - 1e-9)).astype(int)
        most = max(most, int(n.sum()))
        steps.append((ends, n))
    out = []
    for ends, n in steps:
        if n is None:
            # A single span gets every spare step on this axis.
            out.append(np.linspace(*ends, most + 1))
            continue
        widths = np.diff(ends)
        spare = most - int(n.sum())
        while spare:
            pitch = widths / n
            wide = np.flatnonzero(pitch >= 0.5 * pitch.max())
            if spare < len(wide):
                wide = wide[np.argsort(-pitch[wide], kind="stable")[:spare]]
            n[wide] += 1
            spare -= len(wide)
        # Match linspace on each span, restarting at the exact knot.
        # A zero step from underflow needs linspace's divide-first path.
        pitch = widths / n
        if (n == n[0]).all() and pitch.all():
            runs = np.arange(n[0], dtype=float) * pitch[:, None] + ends[:-1, None]
            t = np.append(runs, ends[-1])
        else:
            t = np.concatenate([np.linspace(a, b, m, endpoint=False)
                                for a, b, m in zip(ends, ends[1:], n)] + [ends[-1:]])
        out.append(t)
    return out


def section_bumps(surface, axis, sections, samples, *, reverse=False):
    """Locate narrow bumps on selected open sections of a surfacing.Surface.

    For axis="u", walk u from 0 to 1 at each fixed v in sections.
    For axis="v", fix u and walk v. The samples are evenly spaced,
    including the ends. Set reverse=True to start at 1, or use
    section_bumps_both to check both directions. Return one
    {"section", "deg", "uv"} per cut in input order, with uv=None
    for a zero score. UVs locate the peak on a fixed-UV zebra scan.

    This diagnostic uses the open-section bump test in face_metrics.
    It reads the whole parameter interval without trims or seam wrapping.
    A peak between sections can still be missed. It does not grade a face.
    """
    if not isinstance(reverse, (bool, np.bool_)):
        raise ValueError("reverse must be a boolean")
    rows, = _section_bump_walks(surface, axis, sections, samples, (-1 if reverse else 1,))
    return rows


def section_bumps_both(surface, axis, sections, samples):
    """Return (forward, reverse) as two lists of section_bumps readings.

    Both lists follow the input order of the cuts. Share the spline
    derivatives but search from each end independently. A different
    starting end can change which extrema bracket a bump and where
    the peak is found. The same open, untrimmed restrictions apply.
    """
    return _section_bump_walks(surface, axis, sections, samples, (1, -1))


@njit(cache=True)
def _section_bump(k, speed, steps, eps, direction, arc):
    """Score one validated open cut, measuring length from the requested end."""
    # _section_combs checked every station. There are no gaps to
    # split or seams to wrap. Reverse the actual intervals too, since
    # even a linspace can have unequal steps.
    speed, steps = speed[::direction], steps[::direction]
    arc[0] = 0.
    for i in range(1, len(k)):
        arc[i] = arc[i-1] + 0.5 * (speed[i-1] + speed[i]) * steps[i-1]

    # Keep the grader's contiguous _bump signature in both directions.
    # A strided view would compile the entire scorer again after grading.
    def reverse_row():
        for j in range(len(k) // 2):
            k[j], k[-1-j] = k[-1-j], k[j]

    if direction < 0:
        reverse_row()
    result = _bump(k, arc, eps, np.int64(0), 0.)
    if direction < 0:
        reverse_row()
    return result


def _section_bump_walks(surface, axis, sections, samples, directions):
    from .surfacing import Surface, _probe_block_size, _probe_blocks

    if not isinstance(surface, Surface) or surface.uperiodic or surface.vperiodic:
        raise ValueError("expected a nonperiodic spline surface")
    if axis not in ("u", "v"):
        raise ValueError("expected axis 'u' or 'v'")
    if not isinstance(samples, (int, np.integer)) or samples < 5:
        raise ValueError("a bump needs at least five stations")
    cuts = np.asarray(sections, float)
    if cuts.ndim != 1 or not len(cuts) or not np.all((0 <= cuts) & (cuts <= 1)):
        raise ValueError("expected section parameters in [0, 1]")

    e = _BSplineFace.from_surface(surface, cache_grid=True)
    along = np.linspace(0., 1., int(samples))
    steps = np.diff(along)
    results = tuple([] for _ in directions)
    eps = np.radians(KINK_DEG)
    # Keep complete scalar walks for the scorer, even across strip edges.
    # Share the basis work across at least a span's worth of cuts.
    transverse_degree = e.q if axis == "u" else e.p
    batch = max(transverse_degree + 1, _probe_block_size(along.nbytes))
    for rows in _probe_blocks(len(cuts), batch):
        speed, curvature = _section_combs(e, axis, cuts[rows], along)
        arc = np.empty_like(along)
        for direction, result in zip(directions, results):
            path = along[::direction]
            for r, t in enumerate(cuts[rows]):
                value, i = _section_bump(curvature[r], speed[r], steps, eps, direction, arc)
                uv = [float(path[i]), float(t)] if axis == "u" else [float(t), float(path[i])]
                result.append({"section": float(t), "deg": float(np.degrees(value)), "uv": uv if value else None})
        del speed, curvature, arc
    return results


def _section_combs(e, axis, cuts, along):
    """Stream derivative grids, retaining transverse speeds only for a possible collapse."""
    from OCP.Precision import Precision
    from .surfacing import _BASIS_CACHE_MAX_ENTRY, _probe_block_size, _probe_blocks

    a = 0 if axis == "u" else 1
    # Keep a one-cut request on the same matrix products as a batch.
    # A matrix-vector product can move a peak at the visibility limit.
    if len(cuts) == 1:
        cuts = cuts.repeat(2)
    speed, curvature = np.empty((2, len(cuts), len(along)))
    # Budget for the derivative grids, the basis and the U projection.
    width = max(len(cuts), e.A.shape[a], e.A.shape[1])
    block = _probe_block_size(width * e.A.shape[2] * e.A.itemsize)

    def strip(cols):
        u, v = (along[cols], cuts) if a == 0 else (cuts, along[cols])
        D = e.grid_derivs(u, v, order=2) if e.rational else _open_comb_derivs(e, u, v, _BASIS_CACHE_MAX_ENTRY)
        # A single cut has zero transverse extent. Both tangent scales
        # refer to the full [0, 1] domains, independent of strip size.
        combs = _regular_comb_grid(D[1, 0], D[0, 1], D[2, 0], D[0, 2],
                                   1., 1., Precision.Confusion_s()**2, None)
        if combs is None:
            raise ValueError("singular surface on a sampled section")
        return tuple(x.reshape(len(u), len(v)).swapaxes(a, 1)
                     for x in (combs[a][0], combs[a][1], combs[1-a][0]))

    across = None
    low, high = np.inf, 0.
    # A taper can first show its full range at opposite edges. Visit
    # both ends before the interior to avoid replaying most of a cut.
    strips = list(_probe_blocks(len(along), block))
    if len(strips) > 2:
        strips.insert(1, strips.pop())
    for i, cols in enumerate(strips):
        speed[:, cols], curvature[:, cols], transverse = strip(cols)
        if transverse.shape == speed.shape:
            across = transverse
            break
        if across is None:
            # The largest speed bounds every cut's median. If the range
            # ever permits a collapse, recover earlier strips with the
            # same matrix shapes and keep the remaining speeds directly.
            low, high = min(low, transverse.min()), max(high, transverse.max())
            if low < SINGULAR * high:
                across = np.empty_like(speed)
                for prior in strips[:i]:
                    across[:, prior] = strip(prior)[2]
        if across is not None:
            across[:, cols] = transverse
        del transverse
    for speeds in (speed, across):
        if speeds is None:
            continue
        for row in speeds:
            low = row.min()
            if low < SINGULAR * row.max() and low < SINGULAR * np.median(row):
                raise ValueError("singular surface on a sampled section")
    return speed, curvature


def face_metrics(shape, grid=None, size=None, info=None, form=None, reference=None):
    """Per face: {"face", "kmax" (1/mm, largest iso-curve normal curvature),
    "rate" (max |dk/ds| x size^2, dimensionless), "cvEnergy" (size^4 mean
    (dk/ds)^2, dimensionless: the curvature-variation energy, 0 for a
    circle), "extrema" (significant curvature extrema on the iso-curve
    furthest over its limit), "extremaLimit" (that limit: `EXTREMA_OPEN`,
    or `EXTREMA_CLOSED` when "closed", plus what a form allows), "closed" (that iso-curve closes on
    itself), "inflections" (most sign changes of k on one iso-curve),
    "wiggle" (bool: an iso-curve over its limit), "point" (where the rate
    peaks), "turn" (the middle curvature extremum of the iso-curve reported,
    None with none)}. k is the normal curvature of the iso-curve (u or v =
    const), dk/ds along it, from the derivatives of the surface up to third
    order. `maskedSamples` counts in-face points skipped per direction
    for a missing normal or a vanishing or unusually slow tangent.
    `grid`: comb stations per axis, None for each face's own
    (`_comb_stations`, reported as "grid"). `bump`: {"deg", "point"} of the
    worst self-cancelling bump (`_bump`), graded where no form or reference
    is given; at KINK_DEG the face is a "wiggle" whatever its extrema.
    A visible bump also records its own section's "closed" flag. The
    curve with the most extrema can be a different one.
    `singular` flags a face with at least one such sample. `combSections`
    counts stretches with at least three usable points in each direction.

    Open and closed iso-curves. A wiggle is curvature that turns more often
    than the curve's shape makes it. An open iso-curve may have one bump and
    one dip (`EXTREMA_OPEN`, 2); a third extremum is a second bump on its
    comb, unless the curve is straight between them (two rounded corners
    with a flat between: `_most_between_rests`; the count is then the
    most on one stretch between such rests). A closed one has no ends to start or stop on: its extrema
    alternate round it, so they come in pairs, and every closed plane curve
    that is not a circle has at least four (the four-vertex theorem:
    Mukhopadhyaya 1909 for convex curves, Kneser 1912 for simple ones). An
    ellipse has exactly those four, a ripple on it adds a pair, so a closed
    iso-curve is allowed `EXTREMA_CLOSED` (4) and fails at six. The open
    rule agrees: cut into two faces between extrema, a closed curve with
    six leaves three on one of them however it is cut, one with four can
    leave two on each. (A closed iso-curve that is not a plane section need
    not have four extrema of normal curvature; it is held to the same four,
    what two faces cut from it may have between them.) The seam, where the
    face's parameters start, is not a place on a closed curve, and reading
    it as two ends is what failed every elliptic tube on three extrema
    while a circular one passed: the walk goes round instead
    (`_turns_closed`). Each stretch left by a trim is graded independently
    as an open arc, including any stretch that crosses the seam.
    Assumed: an iso-curve is closed when its two ends meet within the
    class-A G0 and G1 limits (`thresholds`).

    Judged against a form. A face that stands for a large piece of a body
    (a whole car side between its star points) crosses the body's own
    shoulders, sills and arches, and its iso-curves turn as often as the
    body does; counting them against one bump and one dip fails every such
    face whatever its quality. With `form` (a `MeshForm` of the surface the
    face was made to follow, or any callable (points, unit tangents) ->
    normal curvature), an iso-curve is graded by the turns of its comb
    less the form's comb along the same points (the same walk, the same
    limits): a face that follows the form, turn for turn, adds none, and a
    ripple on it is a ripple on the difference ("addedExtrema"). Counting
    the form's own turns instead and allowing as many was fragile: a narrow
    peak read by the face and smoothed in the form's facets moved the count
    by half on the car (21 against 10 on combs that lie on each other).

    Judged against a reference. With `reference` (a callable like `form`,
    such as `MirrorForm` of a mirror-averaged source skin), an iso-curve
    passes when (a) it has no more significant extrema than the reference
    has along the same points ("referenceExtrema"; at least the flat limit),
    and (b) the shape the face adds to the reference has no ripple the eye
    sees. (b) integrates the comb difference twice along the arc to the
    normal offset the face adds, takes out the best quadratic (a constant
    curvature misfit, the deviation gate's business), and reads each
    half-wave between sign changes of what is left: amplitude a over a
    wavelength of twice its length. On a complete loop only a constant
    quadratic is periodic. Centre each integral in arclength and follow
    half-waves through the seam. A sine ripple a sin(2 pi s / L) turns
    its comb by 4 pi^2 a / L from crest to trough, so the half-wave is
    visible when that reaches the same KINK_DEG the extrema walk uses:
    no new constant, and at L = 40 mm the line sits at 18 um, between the
    10 um ripple that passes the flat rule and the 50 um that fails it.
    "ripple" reports the worst half-wave {um, mm, deg}, its sampled crest
    on the face ("point"), varying parameter ("axis") and section closure
    ("closed"). These last three are None without a wave. Checked on a
    trimmed cylinder across its seam and six reopened Carrera windows.
    "wiggle" is then the reference verdict. With both inputs,
    "addedExtrema" describes the form difference on the reported
    curve without changing that
    verdict. "simple" keeps the flat-limit verdict (a
    designer-simple score: at most one bump and one dip per open curve)."""
    if info is not None:
        faces, size = info["faces"], size or info["size"]
    elif not size and (panel := _single_panel(shape)) is not None:
        faces, size = [panel], part_size(panel)
    else:
        faces, _, _ = _topology(shape)
        size = size or part_size(shape)
    return _comb_metrics(shape, grid, faces, size, form=form, reference=reference)


class _CombFace:
    """Grid-independent data for one unchanged face during comb screening."""

    def __init__(self, face, *, evaluator=None):
        from OCP.BRepTools import BRepTools

        self.face = face
        if evaluator is not None:
            # The height fitter supplies the current polynomial net.
            # Still read the bounds and check the actual trim on every face.
            evaluator.bounds = BRepTools.UVBounds_s(face)
        self.evaluator = e = _face_eval(face) if evaluator is None else evaluator
        # A spline evaluator already reads the outline to choose one-sided
        # derivatives. Use those same bounds, including for partial trims.
        self.bounds = e.bounds if isinstance(e, _BSplineFace) else BRepTools.UVBounds_s(face)
        self.rectangle = _uv_rectangle(face, *self.bounds)
        self.classifier = None
        self.trim_boxes = None


def _single_panel(shape):
    """Keep one face's geometry for both sizing and dimensional combs."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS
    from .surfacequality import _as_face
    face = _as_face(shape)
    return _CombFace(TopoDS.Face(face)) if face.ShapeType() == TopAbs_FACE else None


def _share_compound_panels(shape):
    """Keep spline arrays for one grade only if they fit one basis budget."""
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS, TopoDS_Iterator
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    remaining = _BASIS_CACHE_MAX_ENTRY
    for child in _panel_leaves(shape):
        if child.ShapeType() != TopAbs_FACE:
            return False
        s = BRep_Tool.Surface_s(TopoDS.Face(child))
        if not isinstance(s, Geom_BSplineSurface) or s.IsUPeriodic() or s.IsVPeriodic():
            return False
        # Count each placed use, including both identity bases, knots,
        # the origin and up to four homogeneous coordinates per pole.
        u, v = s.NbUPoles(), s.NbVPoles()
        knots = u + s.UDegree() + 1 + v + s.VDegree() + 1
        entries = u*u + v*v + knots + 3 + 4*u*v
        # A strict trim walk can retain a UV gap and, per edge, two
        # endpoints plus two corners of the pcurve's pole bounds.
        wires = TopoDS_Iterator(child)
        entries += 2
        while wires.More():
            entries += 8 * wires.Value().NbChildren()
            wires.Next()
        remaining -= 8 * entries
        if remaining < 0:
            return False
    return True


class _Inspection:
    """Geometry for repeated checks of one unchanged B-rep."""

    def __init__(self, shape):
        from .surfacequality import _as_face
        self.shape = _as_face(shape)
        self.topology = _topology(self.shape, seams=True)
        self.panels = [_CombFace(f) for f in self.topology[0]]
        self.evaluators = [p.evaluator for p in self.panels]
        self._spans = {}
        self._span_bytes = 0

    def join_spans(self, index, sides, weight_modes):
        from .surfacing import _BASIS_CACHE_MAX_ENTRY

        # A topology index includes both oriented uses, even on a self-seam.
        if index in self._spans:
            return self._spans[index]
        intervals, fixed = _join_spans(sides, weight_modes)
        size = sum(bounds.nbytes for _, bounds in intervals) + 8 * len(fixed)
        if size and self._span_bytes + size <= _BASIS_CACHE_MAX_ENTRY:
            self._spans[index] = intervals, np.asarray(fixed)
            self._span_bytes += size
        return intervals, fixed

    @cached_property
    def size(self):
        # An open comb can reject a trial before any dimensional report.
        return part_size(self)


@njit(cache=True, error_model="numpy")
def _regular_comb_grid(u, v, uu, vv, du2, dv2, confusion2, singular, rates=None, inside=None):
    """Both combs in one pass, or None if a retained sample may be singular.

    Keep the XYZ reduction order of _dot and normalize the cross product
    before projecting. A last-bit difference can change a turn at the limit.
    For a full report, rates supplies Suv, Suuu, Svvv and two output
    arrays for dk/ds. Only use those arrays when the grid passes.
    A strip passes singular=None to defer the speed ratio test until
    the caller has all retained speeds for each direction.
    """
    def dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    def cross(a, b):
        return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

    def rate(a, b, aa, ab, aaa, sign, square, speed, k, n, length):
        # Same normal derivative as _comb_frame, with no collapsed ends.
        p, q = cross(aa, b), cross(a, ab)
        d = sign*(p[0]+q[0]), sign*(p[1]+q[1]), sign*(p[2]+q[2])
        h = dot(n, d)
        dn = (d[0]-n[0]*h)/length, (d[1]-n[1]*h)/length, (d[2]-n[2]*h)/length
        return ((dot(aaa, n) + dot(aa, dn)) / square - k * 2.0 * dot(a, aa) / square) / speed

    su, ku = np.empty(len(u)), np.empty(len(u))
    sv, kv = np.empty(len(v)), np.empty(len(v))
    if rates is not None:
        uv, uuu, vvv, ru, rv = rates
    umin = vmin = np.inf
    umax = vmax = 0.
    for i in range(len(u)):
        if inside is not None and not inside[i]:
            # A gap terminates both section walks. The raw tangents
            # remain available for testing closure at the grid ends.
            su[i] = sv[i] = ku[i] = kv[i] = np.nan
            if rates is not None:
                ru[i] = rv[i] = np.nan
            continue
        a, b = u[i], v[i]
        E, G = dot(a, a), dot(b, b)
        x, y, z = cross(a, b)
        length = np.sqrt(x*x + y*y + z*z)
        if not (length > 0 and np.isfinite(length) and E > 0 and G > 0):
            return None
        n = x/length, y/length, z/length
        su[i], sv[i] = np.sqrt(E), np.sqrt(G)
        ku[i], kv[i] = dot(uu[i], n)/E, dot(vv[i], n)/G
        if not (np.isfinite(ku[i]) and np.isfinite(kv[i])):
            return None
        if rates is not None:
            ru[i] = rate(a, b, uu[i], uv[i], uuu[i], 1, E, su[i], ku[i], n, length)
            rv[i] = rate(b, a, vv[i], uv[i], vvv[i], -1, G, sv[i], kv[i], n, length)
            if not (np.isfinite(ru[i]) and np.isfinite(rv[i])):
                return None
        umin, umax = min(umin, E), max(umax, E)
        vmin, vmax = min(vmin, G), max(vmax, G)

    # One retained speed above confusion rules out collapse of that
    # whole boundary in _comb_frame. An entirely discarded boundary
    # needs no limiting normal. Bound each retained median from above
    # by its maximum, except when the caller checks speeds across strips.
    if not (umin*du2 > confusion2 and vmin*dv2 > confusion2
            and np.isfinite(umax*du2) and np.isfinite(vmax*dv2)):
        return None
    if singular is not None and not (np.sqrt(umin) >= singular*np.sqrt(umax)
                                     and np.sqrt(vmin) >= singular*np.sqrt(vmax)):
        return None
    return (su, ku), (sv, kv)


def _trim_derivs(panel, us, vs, uv, inside, order):
    """One-sided derivatives where a cut ends a comb inside the UV box."""
    from OCP.TopAbs import TopAbs_ON, TopAbs_OUT
    from OCP.gp import gp_Pnt2d

    e = panel.evaluator

    def breaks(t, knots, degree, axis):
        # A knot of multiplicity m is C^(degree-m). Only consider exact
        # hits with a possible jump through order three. Use the same
        # quadrants for screening and reporting even at a C1 x C2 crossing.
        # The box ends already take their side.
        inner = knots[degree+1:-degree-1]
        values = inner
        if degree > 3:
            repeat = degree - 3
            values = inner[repeat:][inner[repeat:] == inner[:-repeat]]
        wrap = e.wrap[axis] if e.wrap is not None else None
        if wrap is not None:
            t = t.copy()
            _wrap_parameters(t, knots[degree:-degree], wrap[1])
            values = np.append(values, wrap[0])
        hit = np.zeros(len(t), bool)
        if len(values):
            hit[1:-1] = np.isin(t[1:-1], values)
        return hit

    ku = breaks(us, e.tu, e.p, 0)
    kv = breaks(vs, e.tv, e.q, 1)
    if not (ku.any() or kv.any()):
        return None
    on_knot = ku[:, None] | kv[None, :]
    classifier = _classifier(panel)
    sites, sides = [], []
    for index in np.flatnonzero(inside.reshape(len(us), len(vs)) & on_knot):
        u, v = uv[index]
        if classifier.Perform(gp_Pnt2d(u, v)) != TopAbs_ON:
            continue
        # Probe beyond the classifier's ON band, never move the sample.
        # At a crossing the two positive rays can both lie on the outline
        # while the positive quadrant itself has been cut away.
        i, j = divmod(index, len(vs))
        du = 2 * _UV_TOL if ku[i] else 0.
        dv = 2 * _UV_TOL if kv[j] else 0.
        if classifier.Perform(gp_Pnt2d(u + du, v + dv)) != TopAbs_OUT:
            continue
        # Change as few limits as possible. On a horizontal cut the V
        # section ends but the U section can continue through its knot.
        offsets = ((-du, dv), (du, -dv), (-du, -dv)) if du and dv else ((-du, -dv),)
        for a, b in offsets:
            if classifier.Perform(gp_Pnt2d(u + a, v + b)) != TopAbs_OUT:
                sites.append(index)
                sides.append((a < 0 or u == us[-1], b < 0 or v == vs[-1]))
                break
    if sites:
        return np.asarray(sites), e.derivs(uv[sites], left=np.asarray(sides), order=order)


def _comb_derivs(e, us, vs, order, trim):
    """Keep grid positions and substitute only the affected derivatives."""
    D = e.grid_derivs(us, vs, order=order)
    if trim is not None:
        idx, values = trim
        for key in D:
            if key != (0, 0):
                D[key][idx] = values[key]
    return D


def _open_comb_derivs(e, u, v, limit):
    """Only the two tangents and pure second derivatives of a polynomial grid."""
    Bu, Bv, poles = e._tensor_basis(u, v, 2, limit)
    D = {}
    # Keep each full matrix product for rounding, but finish both V
    # derivatives before allocating the next U projection on long sections.
    for a, orders in enumerate(((1, 2), (0,), (0,))):
        x = (Bu[a] @ poles).reshape(len(u), e.A.shape[1], 3)
        for b in orders:
            D[a, b] = (Bv[b] @ x).reshape(-1, 3)
        del x
    return D


def _screen_grid(e, us, vs, *, need_positions=False, combs_only=False, trim=None, inside=None):
    """Two curvature combs on a spline grid, with positions for closure.

    Open graph screens reject singular grids outright. They can skip
    both the closure positions and the mixed partial for pole limits.
    """
    from OCP.Precision import Precision
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    ends = None
    polynomial = trim is None and not need_positions and not e.rational and e.wrap is None
    direct = (polynomial and us[0] == e.umin and us[-1] == e.umax
              and vs[0] == e.vmin and vs[-1] == e.vmax)
    if polynomial and combs_only:
        # Partial grids still need the inside limit at a trimmed knot.
        u, v = (us, vs) if direct else e._parameters(us, vs, None)
        D = _open_comb_derivs(e, u, v, _BASIS_CACHE_MAX_ENTRY)
    elif direct:
        X, Bv = e._tensor_factors(us, vs, 2, _BASIS_CACHE_MAX_ENTRY)
        D = {(a, b): (Bv[b] @ X[a]).reshape(-1, 3) for a, b in ((1, 0), (0, 1), (2, 0), (0, 2))}
    else:
        D = _comb_derivs(e, us, vs, 2, trim)
    combs = _regular_comb_grid(D[1, 0], D[0, 1], D[2, 0], D[0, 2],
                               (us[-1]-us[0])**2, (vs[-1]-vs[0])**2,
                               Precision.Confusion_s()**2, SINGULAR, inside=inside)
    if direct and not combs_only:
        # Keep the full V contraction for each of the two U ends. At a
        # clamped V end the basis selects a single column of X exactly.
        # Shortening a general V product can round differently at G0.
        V = Bv[0]
        if V[0, 0] == V[-1, -1] == 1 and np.count_nonzero(V[[0, -1]]) == 2:
            ends = ((V @ X[0][[0, -1]]).swapaxes(0, 1) + e.origin,
                    X[0][:, [0, -1]] + e.origin)
        else:
            D[0, 0] = (V @ X[0]).reshape(-1, 3) + e.origin
        if combs is None:
            # The general frame needs the mixed partial at collapsed poles.
            D[1, 1] = (Bv[1] @ X[1]).reshape(-1, 3)
    return D, ends, combs


def _report_needs_strips(e, m, n):
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # A polynomial grid needs five temporary XYZ derivatives. A rational
    # grid holds all ten homogeneous products until the quotient finishes.
    scalars = len(_DERIV) * 4 if e.rational else 5 * 3
    return scalars * m * n * e.A.itemsize > _BASIS_CACHE_MAX_ENTRY


def _strip_report(e, us, vs, gap, bend, trim=None, inside=None):
    """Keep scalar comb grids and section ends for a dense spline report."""
    from OCP.Precision import Precision
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    m, n = len(us), len(vs)
    if not _report_needs_strips(e, m, n):
        return None
    row_bytes = n * e.A.itemsize
    if e.rational:
        from .surfacing import _grid_quotient_kernel

        quotient = _grid_quotient_kernel()
        if quotient is None or not _jit_errors_ok():
            return None
        orders = _DERIV
        channels = 4 + 3  # homogeneous inputs plus separate Cartesian results
    else:
        orders = [key for key in _DERIV if key not in ((2, 1), (1, 2))]
        channels = 3
    # Split only the batch axis to preserve the rounding of each V product.
    step = max(1, _BASIS_CACHE_MAX_ENTRY // (len(orders) * channels * row_bytes))
    u, v = e._parameters(us, vs, None)
    X, Bv = e._tensor_factors(u, v, 3, _BASIS_CACHE_MAX_ENTRY)
    du2, dv2 = (us[-1]-us[0])**2, (vs[-1]-vs[0])**2
    confusion2 = Precision.Confusion_s()**2
    combs = tuple((np.empty(m*n), np.empty(m*n)) for _ in range(2))
    rates = np.empty(m*n), np.empty(m*n)
    pu, tu = np.empty((2, n, 2, 3))
    pv, tv = np.empty((2, m, 2, 3))
    work = np.empty((len(orders), step, n, 3))
    starts = range(0, m, step)
    if e.rational:
        from itertools import chain

        raw = np.empty((len(orders), step, n, 4))
        keys = sorted(range(len(orders)), key=orders.__getitem__)
        # A pole at either U end requires the full directional frame.
        # Check both before dividing out weights across the interior.
        if len(starts) > 2:
            starts = chain((0, starts[-1]), starts[1:-1])
    for start in starts:
        stop = min(start + step, m)
        sites = slice(start*n, stop*n)
        rows = work[:, :stop-start]
        products = raw[:, :stop-start] if e.rational else rows
        for block, (a, b) in zip(products, orders):
            np.matmul(Bv[b], X[a][start:stop], out=block)
        if e.rational:
            # Keep the local frame until closure. Replay the whole grid
            # for NumPy diagnostics if any quotient failed, even off trim.
            quotient(tuple(products[i].reshape(-1, 4).T for i in keys),
                     tuple(rows[i].reshape(-1, 3).T for i in keys))
            if not np.isfinite(rows).all():
                return None
        if trim is not None:
            idx, values = trim
            lo, hi = np.searchsorted(idx, [sites.start, sites.stop])
            if lo < hi:
                local = idx[lo:hi] - sites.start
                for block, key in zip(rows[1:], orders[1:]):
                    block.reshape(-1, 3)[local] = values[key][lo:hi]
        p, su, sv = rows[:3]
        if start == 0:
            pu[:, 0], tu[:, 0] = p[0], su[0]
        if stop == m:
            pu[:, 1], tu[:, 1] = p[-1], su[-1]
        pv[start:stop], tv[start:stop] = p[:, [0, -1]], sv[:, [0, -1]]
        jets = rows.reshape(len(orders), -1, 3)
        a, b, aa, ab, bb, aaa = jets[1:7]
        bbb = jets[-1]
        part = _regular_comb_grid(a, b, aa, bb, du2, dv2, confusion2, None,
                                  (ab, aaa, bbb, rates[0][sites], rates[1][sites]),
                                  None if inside is None else inside[sites])
        if part is None:
            return None
        for (sp, k), (speed, curvature) in zip(combs, part):
            sp[sites], k[sites] = speed, curvature
    # The singularity test uses the median of all retained speeds on
    # this axis. A strip median can be higher or lower. Only compute
    # the whole-face median if the maximum cannot certify every site.
    for sp, _ in combs:
        slowest = np.nanmin(sp)
        if slowest < SINGULAR*np.nanmax(sp):
            if not _jit_errors_ok():
                return None
            median = np.median(sp if inside is None else sp[inside])
            if slowest < SINGULAR*median:
                return None
    closed = _closed(pu + e.origin, tu, gap, bend), _closed(pv + e.origin, tv, gap, bend)
    V, P = Bv[0], X[0]

    def point(index):
        # Replay a full V row for each winning marker to keep rounding.
        i, j = divmod(index, n)
        p = (V @ P[i:i+1])[0, j]
        if e.rational:
            p = p[:3] / p[3]
        return p + e.origin

    return combs, rates, closed, point


def _report_grid(e, us, vs, trim=None, inside=None):
    """Keep positions and tangents for the report once the rates are known."""
    from OCP.Precision import Precision
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    full = e.rational or trim is not None
    if full:
        D = _comb_derivs(e, us, vs, 3, trim)
    else:
        # The two mixed cubics enter only the limiting normal derivative
        # at a collapsed boundary. Keep the factors until the speed and
        # normal checks say whether to compute them.
        u, v = e._parameters(us, vs, None)
        X, Bv = e._tensor_factors(u, v, 3, _BASIS_CACHE_MAX_ENTRY)
        mixed = (2, 1), (1, 2)
        D = {(a, b): (Bv[b] @ X[a]).reshape(-1, 3)
             for a, b in _DERIV if (a, b) != (0, 0) and (a, b) not in mixed}
    rates = np.empty(len(D[1, 0])), np.empty(len(D[1, 0]))
    combs = _regular_comb_grid(D[1, 0], D[0, 1], D[2, 0], D[0, 2],
                               (us[-1]-us[0])**2, (vs[-1]-vs[0])**2,
                               Precision.Confusion_s()**2, SINGULAR,
                               (D[1, 1], D[3, 0], D[0, 3], *rates), inside)
    if combs is not None:
        # Release the higher derivatives before allocating positions
        # for closure, callbacks and the worst-point markers.
        D = {k: D[k] for k in _DERIV[:3] if k in D}
    elif not full:
        for a, b in mixed:
            D[a, b] = (Bv[b] @ X[a]).reshape(-1, 3)
    if not full:
        D[0, 0] = (Bv[0] @ X[0]).reshape(-1, 3)
        D[0, 0] += e.origin
    return D, combs, rates


class _GridUV:
    """Row-major UV pairs for spline trims, materialized only at query sites."""

    def __init__(self, us, vs):
        self.us, self.vs = us, vs

    def __len__(self):
        return len(self.us) * len(self.vs)

    def __iter__(self):
        # Pointwise fallback for unsupported wires.
        from itertools import product
        return product(self.us, self.vs)

    def __getitem__(self, indices):
        if isinstance(indices, (int, np.integer)):
            i, j = divmod(indices, len(self.vs))
            return self.us[i], self.vs[j]
        if isinstance(indices, np.ndarray) and indices.dtype == bool:
            indices = np.flatnonzero(indices)
        i, j = np.divmod(indices, len(self.vs))
        return np.stack((self.us[i], self.vs[j]), axis=-1)


def _can_share_mesh_samples(form):
    """Only built-in projections can skip repeated callback invocations."""
    if type(form) is MirrorForm:
        if "offset" in vars(form) or "_flip" in vars(form):
            return False
        form = form.form
    return type(form) is MeshForm and "offset" not in vars(form)


@njit(cache=True)
def _reference_grid_steps(p, d, speed, w, along_u, out):
    """Write the Hermite lengths in UV storage order without a grid of chord vectors."""
    du, dv = (1, 0) if along_u else (0, 1)
    for i in range(speed.shape[0] - du):
        for j in range(speed.shape[1] - dv):
            weight = w[i if along_u else j]

            def middle(k):
                chord = p[i+du, j+dv, k] - p[i, j, k]
                return chord - weight * (d[i, j, k] + d[i+du, j+dv, k])

            x, y, z = middle(0), middle(1), middle(2)
            ends = weight * (speed[i, j] + speed[i+du, j+dv])
            out[i, j] = ends + np.sqrt(x*x + y*y + z*z)


def _reference_steps(points, tangents, speed, along):
    """Integrate speed on each spline interval, symmetrically in its two ends."""
    # Simpson's rule on the cubic Hermite interpolant. The midpoint
    # derivative times 2h/3 is the chord less h/6 times the end tangents.
    w = np.diff(along) / 6.
    lengths = np.empty_like(speed)
    if hasattr(_reference_grid_steps, "py_func") and _jit_errors_ok():
        # U sections are transposed views. Walk the original grid in
        # either direction with the same compiled array layout.
        if speed.flags.f_contiguous:
            _reference_grid_steps(points.swapaxes(0, 1), tangents.swapaxes(0, 1), speed.T, w, True, lengths.T)
        else:
            _reference_grid_steps(points, tangents, speed, w, False, lengths)
    else:
        middle = np.diff(points, axis=1)
        middle -= w[:, None] * (tangents[:, :-1] + tangents[:, 1:])
        lengths[:, :-1] = w * (speed[:, :-1] + speed[:, 1:]) + np.sqrt(_dot(middle, middle))
    lengths[:, -1] = 0.  # no outgoing interval, even at a repeated endpoint
    return lengths


def _comb_metrics(shape, grid, faces, size=None, *, panel_loops=None, form=None, reference=None,
                  bracket_turns=False, floor=MIN_STATIONS, per_span=SPAN_STATIONS):
    """Without a size, return only the checks needed to screen candidate faces.

    Open curves need no bounding box. A curve whose ends meet within the
    absolute G0 cap still needs the same size-dependent closure decision
    as a full report. Checked on open graphs and periodic tubes.
    """
    eps = np.radians(KINK_DEG)
    checks_only = size is None
    gap = CLASSES["A"]["G0"] if checks_only else thresholds("A", size)["G0"]
    bend = CLASSES["A"]["G1"]
    out = []
    if grid is not None and (not isinstance(grid, (int, np.integer)) or grid < 3):
        raise ValueError("comb grid needs at least three points per axis")
    # The built-in mesh sees identical points in both directions. Keep
    # the field local to this face. Mixed and custom callbacks can have
    # side effects and still get every original call in order.
    mesh = form if reference is None else reference if form is None else None
    share = _can_share_mesh_samples(mesh)

    def measure(fi, face):
        """Append one reading and return the panel only if it needs a finer grid."""
        nonlocal size, gap
        panel = face if isinstance(face, _CombFace) else _CombFace(face)
        f, e = panel.face, panel.evaluator
        u0, u1, v0, v1 = panel.bounds
        if grid is None:
            us, vs = _comb_stations(panel, floor, per_span)
            g = len(us)
        else:
            g = grid
            us = np.linspace(u0, u1, g)
            vs = us if (u0, u1) == (v0, v1) else np.linspace(v0, v1, g)
        # A spline evaluates derivatives from the two axes. Only the
        # classifier and one-sided knot limits need individual UV pairs.
        if not isinstance(e, _BSplineFace):
            uv = np.column_stack([np.repeat(us, g), np.tile(vs, g)])
        elif not panel.rectangle:
            uv = _GridUV(us, vs)
        if panel.rectangle:
            inside = np.ones(g * g, bool)
        elif checks_only and panel_loops is not None and len(faces) == 1:
            inside = _panel_inside(face, uv, us, vs, panel_loops)
        elif isinstance(e, _BSplineFace) and e.wrap is None:
            inside = _spline_inside(face, uv, us, vs)
        else:
            inside = _inside(f, uv)
        if isinstance(e, _ElementaryFace) and e.radius is None and not inside.all():
            # A planar rim can be thinner than the pitch of the full
            # bounding-box grid. Its curvature is constant everywhere,
            # but still require real, in-trim stretches in both directions.
            mask = inside.reshape(g, g)
            if not all((m[:-2] & m[1:-1] & m[2:]).any() for m in (mask, mask.T)):
                local = _plane_grid(f, e, us, vs)
                if local is not None:
                    us, vs, uv, inside = local
        kept = inside.size if panel.rectangle else np.count_nonzero(inside)
        if kept < 3:
            return None
        # Screening counts curvature turns. Only a dimensional report needs
        # curvature rates and hence third derivatives, even at collapsed poles.
        D = ends = combs = rates = None
        fast = (isinstance(e, _BSplineFace) and hasattr(_regular_comb_grid, "py_func")
                and np.geterr()["under"] == "ignore")
        order = 2 if checks_only else 3
        trim = None
        if isinstance(e, _BSplineFace) and not panel.rectangle:
            trim = _trim_derivs(panel, us, vs, uv, inside, order)
        # Form and reference callbacks receive tangents on the full grid.
        mask = inside if kept < inside.size and form is None and reference is None else None
        compact = point = None
        if fast and not checks_only and form is None and reference is None:
            compact = _strip_report(e, us, vs, gap, bend, trim, mask)
        if compact is not None:
            combs, rates, closed_axes, point = compact
        elif fast and checks_only:
            D, ends, combs = _screen_grid(e, us, vs, trim=trim, inside=mask,
                                          need_positions=form is not None or reference is not None)
        elif fast:
            D, combs, rates = _report_grid(e, us, vs, trim, mask)
        elif isinstance(e, _BSplineFace):
            D = _comb_derivs(e, us, vs, order, trim)
        else:
            D = e.derivs(uv)
        if combs is None:
            shared = _comb_normal(np.cross(D[1, 0], D[0, 1]))
        # Only the regular kernel guarantees finite rates at all kept sites.
        trimmed = combs is not None and kept < inside.size
        exterior = ~inside if trimmed and (not checks_only or mask is None) else None
        maximum = np.max if combs is not None and not trimmed else np.nanmax
        masked = {}
        sections = {"u": 0, "v": 0}
        infl_max, rate, cv, wpt, kmax = 0, 0.0, 0.0, 0, 0.0
        rep = (-EXTREMA_OPEN, 0, False, None, 0)       # the iso-curve furthest over its limit: (excess, extrema, closed, turn, added)
        simple = False                                 # an iso-curve over the flat limit (`reference` mode)
        worst_ripple, ref_rep = (0.0, 0.0, 0.0), 0     # (turn rad, amplitude mm, wavelength mm); reference extrema of the reported curve
        ripple_at = ripple_axis = ripple_closed = None
        field = offsets = None
        bump, bump_at, bump_closed = 0.0, None, False
        for tag, a, width in (("u", (1, 0), v1 - v0), ("v", (0, 1), u1 - u0)):
            Sa = D[a] if D is not None else None
            ax = 0 if tag == "u" else 1
            if combs is not None:
                sp, kn = combs[ax]
                # Callback grids still need their exterior masked here.
                if exterior is not None and mask is None:
                    kn[exterior] = np.nan
                masked[tag] = 0
            else:
                Saa = D[(2, 0)] if tag == "u" else D[(0, 2)]
                n, dn = _comb_frame(D, tag, g, width, shared, derivative=not checks_only)
                Ea = _dot(Sa, Sa)
                sp = np.sqrt(Ea)
                # U and V can have arbitrary, independent parameter units.
                # Pooling speeds can hide the entire comb across a narrow strip.
                med = np.median(sp[inside])
                ok = inside & (sp > 0) & (sp >= SINGULAR * med) & (_dot(n, n) > 0)
                masked[tag] = int(np.count_nonzero(inside & ~ok))
                if not ok.any():
                    continue
                Ea[~ok] = np.nan          # avoid dividing by a collapsed parallel's speed
                kn = _dot(Saa, n) / Ea
            along = us if tag == "u" else vs
            # The length from each station to the next. The last one only closes a loop.
            h = along[1] - along[0] if grid is not None else np.diff(along, append=2*along[-1] - along[-2])
            # Only the two grid axes can trade places. Keep XYZ last.
            K = kn.reshape(g, g).swapaxes(ax, 1)
            SP = sp.reshape(g, g).swapaxes(ax, 1)
            if compact is not None:
                closed = closed_axes[ax]
            else:
                points = ends[ax] if ends is not None else D[0, 0].reshape(g, g, 3).swapaxes(ax, 1)
                tangents = Sa.reshape(g, g, 3).swapaxes(ax, 1)
                closed = _closed(points, tangents, gap, bend)
                if size is None and closed.any():
                    size = part_size(shape)
                    gap = thresholds("A", size)["G0"]
                    closed = _closed(points, tangents, gap, bend)
            # A fit can request both turn walks even without the compiled
            # grid kernel. Only complete open rows admit the batch screen.
            complete = checks_only and ((combs is not None and panel.rectangle)
                                        or (bracket_turns and np.isfinite(K).all()))
            if complete and form is None and reference is None and not closed.any():
                # Every row is a complete open section with the same limit.
                # A candidate screen only reports the largest count, without
                # a turn marker or inflections. Still compare both directions.
                count = _open_comb_peak(K, SP * h, eps, bracket=bracket_turns)
                sections[tag] = len(K)
                if (count - EXTREMA_OPEN, count) > rep[:2]:
                    rep = (count - EXTREMA_OPEN, count, False, None, count)
                continue
            if not checks_only:
                if combs is not None:
                    dk = rates[ax]
                    if exterior is not None:
                        # Keep NaN breaks in kn, but zero the private rates
                        # as nanmean would. Only a positive peak wins a marker.
                        dk[exterior] = 0.
                else:
                    Saaa = D[(3, 0)] if tag == "u" else D[(0, 3)]
                    dk_da = (_dot(Saaa, n) + _dot(Saa, dn)) / Ea - kn * 2.0 * _dot(Sa, Saa) / Ea
                    dk = dk_da / np.sqrt(Ea)
                kmax = max(kmax, float(maximum(np.abs(kn))))
                np.abs(dk, out=dk)  # private rate grid, only magnitudes are reported
                peak = dk.max() if combs is not None else np.nanmax(dk)
                r_ = peak * size * size
                if r_ > rate:
                    rate = float(r_)
                    wpt = int(dk.argmax() if combs is not None else np.nanargmax(dk))
                if grid is None:
                    # Each station stands for half the gap on either side.
                    wu, wv = (np.convolve(np.diff(t), [0.5, 0.5]) for t in (us, vs))
                    cells = np.outer(wu, wv).ravel() * np.isfinite(dk)
                    energy = np.nansum(dk ** 2 * cells) / np.sum(cells * inside)
                else:
                    energy = (dk ** 2).sum() / kept if combs is not None else np.nanmean(dk ** 2)
                cv = max(cv, size ** 4 * float(energy))
            # All walks and ripple tests read the same directional lengths.
            # Rebuilding this grid for each row would cost cubic work.
            if reference is not None and isinstance(e, _BSplineFace):
                # A tilt in space should not become a ripple just because
                # the spline traverses the same line at varying speed.
                seg = _reference_steps(points, tangents, SP, along)
            else:
                seg = SP * h
            if not checks_only and form is None and reference is None:
                # Both directions compete for one marker on this face and grid.
                value, r, j = _worst_bump(K, np.ascontiguousarray(SP), np.diff(along), closed, eps, bump, np.inf)
                if value > bump:
                    bump, bump_at = value, r * g + j if tag == "v" else j * g + r
                    bump_closed = bool(closed[r] and not np.isnan(K[r, :-1]).any())
            # A complete open row is one uninterrupted stretch. Use the
            # same first winning turn and inflection counts as for trims.
            if (combs is not None and not closed.any()
                    and form is None and reference is None and not bracket_turns):
                summary = _trimmed_comb_peak(K, seg, eps, checks_only)
                if summary is not None:
                    sections[tag], count, r, j, infl = summary
                    infl_max = max(infl_max, infl)
                    if (count - EXTREMA_OPEN, count) > rep[:2]:
                        marker = r * g + j if tag == "v" else j * g + r
                        rep = (count - EXTREMA_OPEN, count, False, marker, count)
                    continue
            sections_ = _comb_sections(K, seg, closed, eps, checks_only)
            if field is None and share:
                field, offsets = mesh._sample(D[0, 0], reference is not None)
            added_ = None
            if form is not None:
                # the turns of the face's comb less the form's: what the face adds to the form (the form's
                # normals may face the other way: its sign is matched row by row)
                tu = Sa / np.maximum(sp, 1e-300)[:, None]
                values = field(tu) if field is not None else form(D[0, 0], tu)
                KF = np.moveaxis(np.asarray(values, float).reshape(g, g), ax, -1)
                sgn = np.where(np.nansum(K * KF, axis=1) >= 0, 1.0, -1.0)[:, None]
                added_ = _comb_sections(K - sgn * KF, seg, closed, eps, True)
            ref_, ripple_ = None, None
            if reference is not None:
                tu = Sa / np.maximum(sp, 1e-300)[:, None]
                values = field(tu) if field is not None else reference(D[0, 0], tu)
                KR = np.moveaxis(np.asarray(values, float).reshape(g, g), ax, -1)
                KR = np.where(np.isnan(K), np.nan, KR)
                KR = np.where(np.nansum(K * KR, axis=1) >= 0, 1.0, -1.0)[:, None] * KR
                ref_ = _comb_sections(KR, seg, closed, eps, True)
                noise = float(getattr(reference, "noise", 0.0))
                shortest = 2.0 * float(getattr(reference, "resolution", 0.0))
                if hasattr(reference, "offset"):
                    # what the face adds, read as its distance off the reference: a point comb aliases a
                    # crisp edge narrower than the samples, which twice integrated reads as metres
                    values = offsets if offsets is not None else reference.offset(D[0, 0])
                    off = np.asarray(values, float).reshape(g, g)
                    off = np.where(np.isnan(K), np.nan, np.moveaxis(off, ax, -1))
                    ripple_ = _ripple_rows(off, seg, closed, noise, shortest, integrate=False)
                else:
                    ripple_ = _ripple_rows(K - KR, seg, closed, noise, shortest, integrate=True)
            for r, loop, turns, inflections in sections_:
                sections[tag] += 1
                infl_max = max(infl_max, inflections)
                count = len(turns)
                added = count if added_ is None else len(next(added_)[2])
                lim = EXTREMA_CLOSED if loop else EXTREMA_OPEN
                if ref_ is not None:
                    simple |= count > lim
                    ref_count = len(next(ref_)[2])
                    rip, crest = ripple_[r]
                    if rip[0] > worst_ripple[0]:
                        worst_ripple = rip
                        ripple_at = r * g + crest if tag == "v" else crest * g + r
                        ripple_axis, ripple_closed = tag, bool(loop)
                    lim = max(lim, ref_count)
                    if rip[0] >= eps:
                        lim = min(lim, count - 1)      # a visible ripple fails the curve whatever its count
                else:
                    # A form can explain the turns of an ordinary comb.
                    # It cannot waive either independent reference test.
                    lim += max(count - added, 0)
                if (count - lim, count) > rep[:2]:
                    # The middle turn in the original grid, including wrapped trims.
                    marker = None
                    if count:
                        j = int(turns[count // 2])
                        marker = r * g + j if tag == "v" else j * g + r
                    rep = (count - lim, count, bool(loop), marker, added)
                    if ref_ is not None:
                        ref_rep = ref_count
        del field, offsets
        excess, ext, loop, wig_at, added = rep
        if checks_only:
            out.append({"singular": any(masked.values()), "combSections": sections, "wiggle": bool(excess > 0),
                        "closed": loop, "extrema": int(ext)})
            return None

        def location(i):
            xyz = point(i) if point is not None else D[0, 0][i]
            return np.round(xyz, 2).tolist()

        allowance = max(int(ext) - added, 0) if reference is None else 0
        out.append({"face": fi, "grid": int(g), "kmax": kmax, "rate": float(rate), "cvEnergy": float(cv),
                    "extrema": int(ext), "closed": loop,
                    "extremaLimit": (EXTREMA_CLOSED if loop else EXTREMA_OPEN) + allowance,
                    "singular": any(masked.values()), "maskedSamples": masked, "combSections": sections,
                    "inflections": int(infl_max), "wiggle": bool(excess > 0 or bump >= eps),
                    "bump": {"deg": float(np.degrees(bump)), "point": None if bump_at is None else location(bump_at),
                             **({"closed": bump_closed} if bump >= eps else {})},
                    **({"addedExtrema": int(added)} if form is not None else {}),
                    **({"referenceExtrema": int(ref_rep), "simple": not simple,
                        "ripple": {"um": 1e3 * worst_ripple[1], "mm": worst_ripple[2],
                                   "deg": float(np.degrees(worst_ripple[0])),
                                   "axis": ripple_axis, "closed": ripple_closed,
                                   "point": None if ripple_at is None else location(ripple_at)}} if reference is not None else {}),
                    "point": location(wpt),
                    "turn": None if wig_at is None else location(wig_at)})
        if grid is None and per_span < _BUMP_REFINEMENT * SPAN_STATIONS and 0 < bump < eps and excess <= 0:
            return panel
        return None

    # Release the derivative and comb grids before refining this panel
    # or sampling the next face. Only the small reading survives in out.
    for fi, face in enumerate(faces):
        panel = measure(fi, face)
        if panel is not None:
            # The lobes set a bump's size, and one beside the face's edge can
            # fall within a station or two of it: three windshield fits read
            # 0.6 to 0.7 deg at 36 stations and 1.7 to 2.1 at 129. Read a bump
            # found below the limit again at twice the stations, then four times.
            finer = _comb_metrics(shape, None, [panel], size, floor=2 * floor, per_span=2 * per_span)
            if finer and finer[0]["wiggle"]:
                out[-1] = {**finer[0], "face": fi}
    return out


@njit(cache=True)
def _ripple_peak(s, r, floor, shortest, crest=None):
    """Keep the first worst turn and optionally write its first crest index."""
    best = (0.0, 0.0, 0.0)
    start, left, amp = 0, s[0], abs(r[0])
    top = 0
    for j in range(1, len(r) + 1):
        if j == len(r):
            right = s[-1]
        elif r[j - 1] < 0 < r[j] or r[j - 1] > 0 > r[j]:
            # Strict sign change only. Interpolate in arclength so the
            # half-wave isn't shortened by a sample at every crossing.
            right = s[j - 1] + (s[j] - s[j - 1]) * r[j - 1] / (r[j - 1] - r[j])
        else:
            if abs(r[j]) > amp:
                amp, top = abs(r[j]), j
            continue
        if j - start >= 3 and not (amp <= floor or right - left < shortest):
            L = 2.0 * float(right - left)
            turn = 4.0 * np.pi ** 2 * float(amp) / L
            if turn > best[0]:
                best = (turn, float(amp), L)
                if crest is not None:
                    crest[0] = top
        if j < len(r):
            start, left, amp = j, right, abs(r[j])
            top = j
    return best


@njit(cache=True)
def _ring_ripple(values, ds, integrate, floor, shortest):
    """One lap, excluding the repeated endpoint but keeping its incoming leg."""
    empty = (0.0, 0.0, 0.0)
    n = len(values) - 1
    # Three sites on one side of the mean and at least one on the other.
    if n < 4:
        return empty, -1
    s = np.empty(n + 1)
    s[0] = 0.
    for i in range(n):
        s[i+1] = s[i] + ds[i]
    if s[n] <= 0:
        return empty, -1

    # A periodic primitive exists only for a zero-mean integrand. Remove
    # the trapezoidal arc mean before each integration and from the offset.
    # Subtract the datum first so even a large uniform bias cancels exactly.
    r = values[:-1].astype(np.float64)
    for order in range(2 if integrate else 0, -1, -1):
        r -= r[0]
        area = 0.
        for i in range(n):
            area += (r[i-1] + r[i]) * ds[(i-1) % n]
        r -= area / (2 * s[n])
        if order:
            prev = r[0]
            r[0] = 0.
            for i in range(1, n):
                step = (prev + r[i]) * ds[i-1] / 2
                prev = r[i]
                r[i] = r[i-1] + step

    # Start after a sign change, wherever the seam is. A sampled zero
    # between opposite signs ends the lobe exactly at that station.
    sites = np.flatnonzero(r)
    first = -1
    for k in range(len(sites)):
        if (r[sites[k-1]] < 0) != (r[sites[k]] < 0):
            first = k
            break
    if first < 0:
        return empty, -1

    best, at = empty, -1
    start = top = sites[first]
    for k in range(first, first + len(sites)):
        i, j = sites[k % len(sites)], sites[(k+1) % len(sites)]
        if abs(r[i]) > abs(r[top]):
            top = i
        if (r[i] < 0) == (r[j] < 0):
            continue
        # Extend from the first and last nonzero sites to the bounding
        # crossings. Never count a zero plateau as added crest width.
        a, b = r[start], r[i]
        left = ds[(start-1) % n] * a / (a - r[start-1])
        right = ds[i] * b / (b - r[(i+1) % n])
        width = (s[i] - s[start] if i >= start else s[n] - s[start] + s[i]) + left + right
        amp = abs(r[top])
        if (i-start) % n + 1 >= 3 and amp > floor and width >= shortest:
            L = 2.0 * width
            turn = 4.0 * np.pi ** 2 * amp / L
            if turn > best[0]:
                best, at = (turn, amp, L), top
        start = top = j
    return best, at


@lru_cache
def _ripple_solver(n):
    # Each run fits [1, s, s²] to one column with n >= 5. Reuse only
    # LAPACK's workspace sizes, never the data or the factorization.
    from scipy.linalg.lapack import dgelsd, dgelsd_lwork

    cutoff = np.finfo(float).eps * n  # match NumPy lstsq(rcond=None)
    work, iwork, info = dgelsd_lwork(n, 3, 1, cutoff)
    if info:
        raise np.linalg.LinAlgError("cannot size reference ripple fit")
    return dgelsd, int(work), iwork, cutoff


def _open_ripples(rows, ds, integrate, floor, shortest):
    """Fit uninterrupted sections with the same station count, each on its own arc coordinates."""
    m, n = rows.shape
    A = np.empty((m, n, 3))
    A[:, :, 0] = 1.
    s = A[:, :, 1]
    s[:, 0] = 0.
    np.cumsum(ds, axis=1, out=s[:, 1:])
    np.multiply(s, s, out=A[:, :, 2])
    if integrate:
        # Curvature to turn, then turn to offset. Each starts at zero.
        for _ in range(2):
            d = np.empty((m, n))
            d[:, 0] = 0.
            np.cumsum(0.5 * (rows[:, 1:] + rows[:, :-1]) * ds, axis=1, out=d[:, 1:])
            rows = d

    solve, work, iwork, cutoff = _ripple_solver(n)
    coeff = np.empty((m, 3, 1))
    for mat, rhs, dest in zip(A, rows[:, :, None], coeff):
        x, _, _, info = solve(mat, rhs, work, iwork, cutoff)
        if info:
            raise np.linalg.LinAlgError("reference ripple fit failed")
        dest[:] = x[:3]
    residual = rows - (A @ coeff)[:, :, 0]
    crest = np.empty(1, np.intp)
    peaks = []
    for lengths, r in zip(s, residual):
        peak = _ripple_peak(lengths, r, floor, shortest, crest)
        peaks.append((peak, int(crest[0]) if peak[0] else None))
    return peaks


def _ripple_rows(values, seg, closed, floor, shortest, *, integrate):
    """Batch complete open rows. Cuts and rings need individual station maps."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    n = values.shape[1]
    if n < 5 or closed.any() or np.isnan(values).any():
        arcs = zip(values, seg, closed)
        if integrate:
            return [_ripple(row, ds, floor, shortest=shortest, closed=loop, locate=True)
                    for row, ds, loop in arcs]
        return [_ripple(None, ds, floor, offset=row, shortest=shortest, closed=loop, locate=True)
                for row, ds, loop in arcs]
    # Bound temporary storage for three design columns, the integrations
    # and the residual. One long section can always be read on its own.
    block = max(1, _BASIS_CACHE_MAX_ENTRY // (7 * n * 8))
    peaks = []
    for i in range(0, len(values), block):
        peaks.extend(_open_ripples(values[i:i+block], seg[i:i+block, :n-1], integrate, floor, shortest))
    return peaks


def _ripple(dk, seg, floor=0.0, offset=None, shortest=0.0, *, closed=False, locate=False):
    """The worst visible half-wave of the shape a comb difference dk (1/mm,
    at samples spaced seg mm; NaN where unused) adds along one iso-curve:
    (turn 4 pi^2 a / L in rad, amplitude a mm, wavelength L mm), over each
    unbroken run, after the best quadratic in arclength (a constant
    curvature misfit) is taken out of the offset (`face_metrics`). A
    complete ring uses the periodic fit and integrals in `_ring_ripple`. A
    half-wave needs three samples to be read at all (two give no crest),
    and one no taller than `floor` (mm, the reference's own noise) cannot
    be told from the reference's lumps, so neither counts; nor does one
    shorter than `shortest` (mm: two edges of a reference mesh, the least
    that carries a crest), which the reference cannot show. With `offset`
    (mm at the samples) the face's distance off the reference is read
    directly in place of the twice-integrated dk. With locate, return the
    reading and the winning crest's station in the original sample order."""
    best = (0.0, 0.0, 0.0)
    at = None
    values = dk if offset is None else offset
    ok = ~np.isnan(values)
    if closed and ok[:-1].all():
        best, i = _ring_ripple(values, seg, offset is None, floor, shortest)
        return (best, None if i < 0 else int(i)) if locate else best
    if ok.all():
        runs = ((values, seg[:len(values) - 1], range(len(values))),)
    elif closed:
        # A gap cuts the ring, the parameter seam does not. Follow the
        # comb's sample order, dropping the duplicate endpoint. Each
        # interval uses the outgoing length at its original start site.
        runs = ((values[idx], seg[idx[:-1]], idx) for idx, _ in _stretches(ok, True))
    else:
        edges = np.flatnonzero(np.diff(ok, prepend=False, append=False))
        runs = ((values[a:b], seg[a:b - 1], range(a, b)) for a, b in zip(edges[::2], edges[1::2]))
    for row, ds, indices in runs:
        n = len(row)
        if n < 5:
            continue
        peak, j = _open_ripples(row[None, :], ds[None, :], offset is None, floor, shortest)[0]
        if peak[0] > best[0]:
            best = peak
            if locate:
                at = int(indices[j])
    return (best, at) if locate else best


class MirrorForm:
    """A form read as the mean of itself and its mirror image across the
    plane through `point` with unit `normal`: the curvature of the mirror-
    averaged surface along the given directions, so a lump on one side
    only counts half (the symmetric form is kept whole). `noise` (mm): the
    averaged surface's own lump size, below which `face_metrics` cannot
    tell a face's ripple from the reference's (`_ripple`). Assumes the
    form's normals face the same way (outward) on both sides."""

    def __init__(self, form, point, normal, noise=0.0):
        self.form, self.noise = form, float(noise)
        self.resolution = float(getattr(form, "resolution", 0.0))
        self.p = np.asarray(point, float)
        n = np.asarray(normal, float)
        self.n = n / np.linalg.norm(n)

    def _flip(self, x, offset):
        x = np.asarray(x, float).reshape(-1, 3)
        return x - 2.0 * np.outer((x - offset) @ self.n, self.n)

    def _sample(self, points, need_offset):
        """Both combs use the same feet on each side of the mirror plane."""
        direct, a = self.form._sample(points, need_offset)
        reflected, b = self.form._sample(self._flip(points, self.p), need_offset)

        def along(tangents):
            return 0.5 * (direct(tangents) + reflected(self._flip(tangents, 0.0)))

        return along, 0.5 * (a + b) if need_offset else None

    def offset(self, points):
        """Signed distance from the mirror-averaged surface (`MeshForm.offset`)."""
        return 0.5 * (self.form.offset(points) + self.form.offset(self._flip(points, self.p)))

    def __call__(self, points, tangents):
        return 0.5 * (np.asarray(self.form(points, tangents), float)
                      + np.asarray(self.form(self._flip(points, self.p), self._flip(tangents, 0.0)), float))


def _closed(P, T, gap, bend):
    """Which iso-curves close on themselves: rows of P (m, g, 3) whose first
    and last points meet within `gap` (mm), with the tangents T there
    (along the rows) within `bend` degrees."""
    near = np.linalg.norm(P[:, 0] - P[:, -1], axis=1) <= gap
    if not near.any():
        return near
    a, b = T[:, 0], T[:, -1]
    ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), _dot(a, b)))
    return near & (ang <= bend)


def _inflection_mask(k, ds, eps):
    """Mark intervals with a visible change in curvature sign along the last axis."""
    a, b = k[..., :-1], k[..., 1:]
    changes = np.sign(a) * np.sign(b) < 0
    visible = np.maximum(np.abs(a), np.abs(b)) * ds >= eps
    return changes & visible


def _open_turns(k, ds, eps, bracket=False):
    turns = _turns(k, ds, eps, bracket)
    if len(turns) > EXTREMA_OPEN:
        return _turns_between_rests(k, ds, turns, eps)
    return turns


# Keep the turn list inside the compiled walk through rest selection.
# The Python entry point preserves NumPy diagnostics for strict callers.
_compiled_open_turns = njit(cache=True)(_open_turns)


@njit(cache=True)
def _count_open_rows(K, ds, active, eps, limit, bracket=False):
    """Batch both walks. Only over-limit rows can need the rest rule."""
    peak = 0
    revisit = []
    for r in range(len(K)):
        if active[r]:
            count, ambiguous = _scan_turns(K[r], ds[r], eps, False, None)
            if count > limit:
                revisit.append((r, False))
            else:
                peak = max(peak, count)
            # Both walks have exactly the same state until the first
            # confirmation that would select a different reference.
            if bracket and ambiguous:
                other, _ = _scan_turns(K[r], ds[r], eps, True, None)
                if other > limit:
                    revisit.append((r, True))
                else:
                    peak = max(peak, other)
    return peak, revisit


@njit(cache=True)
def _clear_span_walks(combs, u, v, eps, limit, reverse):
    """Sufficient for a pass. An excess still needs the range and rest tests."""
    for axis in range(2):
        speed, curvature = combs[axis]
        t = u if axis == 0 else v
        stride = len(v) if axis == 0 else 1
        n = len(t)
        widths = np.empty(n-1)
        for i in range(n-1):
            widths[i] = abs(t[i+1] - t[i])
        for row in range(len(speed) // n):
            start = row if axis == 0 else row*n
            stop = start + n*stride
            k = curvature[start:stop:stride]
            speeds = speed[start:stop:stride]
            dt = widths
            for back in range(2 if reverse else 1):
                if back:
                    # The return walk shares the intervals, but starts
                    # each leg at its other end. Reverse speeds too.
                    k, speeds, dt = k[::-1], speeds[::-1], widths[::-1]
                count, ambiguous = _scan_turns(k, dt, eps, False, None, speeds)
                if count > limit or (ambiguous and _scan_turns(k, dt, eps, True, None, speeds)[0] > limit):
                    return False
    return True


def _open_rows(K, seg, eps):
    # In either direction reduce along contiguous rows, as when gathering
    # each stretch by its sample indices. Keep NumPy's sum at the threshold.
    K = np.ascontiguousarray(K)
    ds = np.ascontiguousarray(seg[:, :-1])
    return K, ds, np.ptp(K, axis=1) * ds.sum(axis=1) >= eps


@njit(cache=True, inline="always")
def _swing_range(swing, start, stop):
    """Residual extrema including the implicit zero at the left endpoint."""
    # Two independent comparisons cut the dependency chain in half.
    # Seed both with +0 as in the serial scan, including on ties at -0.
    lo0 = hi0 = lo1 = hi1 = 0.0
    i = start
    while i + 1 < stop:
        lo0, hi0 = min(lo0, swing[i]), max(hi0, swing[i])
        lo1, hi1 = min(lo1, swing[i+1]), max(hi1, swing[i+1])
        i += 2
    if i < stop:
        lo0, hi0 = min(lo0, swing[i]), max(hi0, swing[i])
    return min(lo0, lo1), max(hi0, hi1)


@njit(cache=True)
def _turn_chords(s, turn, block):
    """Largest arc span and interpolation error of the measured turn."""
    gap = error = magnitude = 0.
    for p in range(0, len(s) - 1, block):
        q = min(p + block, len(s) - 1)
        width = s[q] - s[p]
        if not np.finfo(np.float64).tiny <= width < np.inf:
            return np.inf, np.inf, np.inf
        gap = max(gap, width)
        for i in range(p, q + 1):
            t = (s[i] - s[p]) / width
            delta = (turn[i] - turn[p]) - t * (turn[q] - turn[p])
            if not np.isfinite(delta):
                return np.inf, np.inf, np.inf
            error = max(error, abs(delta))
            magnitude = max(magnitude, abs(turn[i]))
    return gap, error, magnitude


@njit(cache=True)
def _chord_loses(s, turn, block, chords, a, b, w, k0, c2, c3, c4, scale, net, best):
    """Bound the swing AND the offset using just the ends of each block."""
    gap, error, magnitude = chords
    fp = np.finfo(np.float64)
    guard = 128 * fp.eps * (b - a)
    size = scale + magnitude + fp.tiny / fp.eps / w
    if not (gap <= w and guard < 1 and size < fp.max / 128):
        return False
    inv = 1. / w
    low = high = prev = offset = 0.
    before = a
    for p in range((a // block + 1) * block, b + block, block):
        i = min(p, b)
        t = (s[i] - s[a]) * inv
        x = turn[i] - turn[a] - w*t * (k0 + t * (c2 + t * (c3 + t*c4)))
        low, high = min(low, x), max(high, x)
        offset += 0.5 * (x + prev) * ((s[i] - s[before]) * inv)
        before, prev = i, x
    # Clipping a block at a or b costs at most twice its error: subtract
    # the chord through the two endpoint errors. For the integrated cubic
    # use max |second derivative| times the squared t interval over eight.
    bend = 2*abs(c2) + 6*abs(c3) + 12*abs(c4)
    # Allow the integral's rounding budget per station for both sums,
    # including the measured turn and subnormal offsets divided by w.
    margin = 2*error + w*bend * (gap*inv)**2 / 8 + guard * size
    # Fine trapezoids integrate a chord exactly. Their weights divided
    # by w sum to one, so both the mean and the smaller side of the swing
    # can move by at most margin. Each counts twice in the score.
    return 2 * (min(-low, high) - abs(offset)) + 4*margin - abs(net) <= best


# On the Carrera windshield, 32-station blocks amortized the interval
# arithmetic on long windows. Short scans showed no consistent gain.
_FORM_BLOCK = 32
_FORM_MIN_SPAN = 2048


@njit(cache=True)
def _curvature_blocks(k):
    """Range of measured curvature in each block, including the final tail."""
    out = np.empty(((len(k) + _FORM_BLOCK - 1) // _FORM_BLOCK, 2))
    for j in range(len(out)):
        start = j * _FORM_BLOCK
        low = high = k[start]
        for i in range(start + 1, min(start + _FORM_BLOCK, len(k))):
            low, high = min(low, k[i]), max(high, k[i])
        out[j, 0], out[j, 1] = low, high
    return out


@njit(cache=True, inline="always")
def _form_at(k, s, a, b, w, da, db, i):
    """Evaluate the Hermite trend in the station test's operation order."""
    t = (s[i] - s[a]) / w
    t2, t3 = t*t, t*t*t
    return k[a] * (1 - 3*t2 + 2*t3) + k[b] * (3*t2 - 2*t3) + w * (da * (t - 2*t2 + t3) + db * (t3 - t2))


@njit(cache=True)
def _added_dominates(k, s, a, b, w, da, db, lobes, margin):
    """Prove the added curvature at the lobes and start spans more than the cubic."""
    low = high = 0.
    for i in lobes:
        added = k[i] - _form_at(k, s, a, b, w, da, db, i)
        low, high = min(low, added), max(high, added)
    change = high - low
    if change <= abs(k[b] - k[a]):
        return False
    # For the same rounded t in [0, 1], the exact Hermite cubic lies
    # between its four Bernstein controls. Allow one guard per end
    # for rounding those controls and evaluating the expanded basis.
    p, q = k[a] + w * da / 3, k[b] - w * db / 3
    lower, upper = min(k[a], p, q, k[b]), max(k[a], p, q, k[b])
    return upper - lower + margin < change


@njit(cache=True)
def _form_dominates(k, s, blocks, a, b, w, da, db, lobes=None):
    """Prove a sampled form range exceeds the entire added curvature range."""
    # A cubic can turn back to the same curvature at both ends. The
    # centre and its flanking extrema are actual stations of the final
    # comparison, so including them still gives a lower bound.
    lower, upper = min(k[a], k[b]), max(k[a], k[b])
    if lobes is not None:
        for i in lobes:
            form = _form_at(k, s, a, b, w, da, db, i)
            lower, upper = min(lower, form), max(upper, form)
    change = upper - lower
    if change == 0.:
        return False
    low = high = 0.
    for j in range((a + 1) // _FORM_BLOCK, b // _FORM_BLOCK + 1):
        # The same divisions and powers as the final form test. They
        # are monotone on [0, 1]. Bound each signed Hermite term in its
        # original operation order, including when a slope is negative.
        start = j * _FORM_BLOCK
        x = (s[max(start, a + 1)] - s[a]) / w
        y = (s[min(start + _FORM_BLOCK - 1, b)] - s[a]) / w
        x2, y2 = x*x, y*y
        x3, y3 = x2*x, y2*y
        ka0, ka1 = k[a] * (1 - 3*y2 + 2*x3), k[a] * (1 - 3*x2 + 2*y3)
        kb0, kb1 = k[b] * (3*x2 - 2*y3), k[b] * (3*y2 - 2*x3)
        da0, da1 = da * (x - 2*y2 + x3), da * (y - 2*x2 + y3)
        db0, db1 = db * (x3 - y2), db * (y3 - x2)
        form_low = min(ka0, ka1) + min(kb0, kb1) + w * (min(da0, da1) + min(db0, db1))
        form_high = max(ka0, ka1) + max(kb0, kb1) + w * (max(da0, da1) + max(db0, db1))
        # Including samples outside a partial end block can only widen
        # this bound. Equality still needs the full station test.
        low = min(low, blocks[j, 0] - form_high)
        high = max(high, blocks[j, 1] - form_low)
        if high - low >= change:
            return False
    return True


@njit(cache=True)
def _bump_is_form(k, s, a, b, w, da, db):
    """Compare the two curvature ranges at every station. A tie stays in play."""
    form_low = form_high = k[a]
    add_low = add_high = 0.0
    for i in range(a + 1, b + 1):
        form = _form_at(k, s, a, b, w, da, db, i)
        form_low, form_high = min(form_low, form), max(form_high, form)
        add_low, add_high = min(add_low, k[i] - form), max(add_high, k[i] - form)
    return form_high - form_low > add_high - add_low


@njit(cache=True)
def _bump(k, s, eps, lap=0, best=0.0):
    """Worst self-cancelling bump on one open section: (turning in rad, station).

    With a previous row's best, return (best, 0) unless this row beats it.

    Extrema alone excuse an isolated bump, since a fair section may have one
    bump and one dip and the bump's own side lobes can stay under the limit.
    What tells a bump from form is that it cancels: a surface pushed out and
    back returns to the direction and the place it left, where a rounded
    corner keeps its turn and a joggle keeps its offset. By its two moments
    the added curvature must then change sign twice, a centre between two
    opposite lobes.

    So take each centre with a lobe either side, over a window reaching up
    to one bump width past the lobes. The trend is the cubic through the
    comb's values and slopes at the window's ends. What is left is
    integrated once for the direction it adds and twice for the offset.
    The bump is the direction's swing, its smaller side counted twice (a
    sine's crest to trough), less the net turn and less twice the net offset
    over the window. It is held to the same turning as every wiggle.

    Extrema closer in curvature than turn eps over the whole section are
    noise. A centre that is straight (`_turns_between_rests`) is the flat
    between two rounds, not a bump. The bump must change the curvature more
    than the trend under it does: on tightly rounded skins (pebble, arm
    link) lobes that only leaned on the form read up to 7 degrees where the
    zebra ran clean, so a bump on form that bends as much as it does is
    left to the extrema count. A closed section (`lap`: the station where
    it is back at its start) has at least four extrema of its own (the
    four-vertex theorem), so its form runs lobe to lobe in half of its
    turning on average. There a bump is one whose lobes lie within half of
    that. Checked on Gaussian bumps of either sign on flat and arched
    sections, and on rounds, bells, joggles, rounded boxes, ellipses and
    spline overshoots, which read none.
    """
    def net_turn(delta, w, ka, kb, da, db):
        return delta - w * (0.5 * (ka + kb) + w * (da - db) / 12)

    n = len(k)
    where = 0
    length = s[-1] - s[0]
    if n < 5 or not length > 0:
        return best, where
    step = eps / length
    ext = [0]
    way, ref = 0, 0
    for i in range(1, n):
        if way == 0:
            if abs(k[i] - k[ref]) >= step:
                way = 1 if k[i] > k[ref] else -1
                ref = i
        elif (k[i] - k[ref]) * way > 0:
            ref = i
        elif abs(k[i] - k[ref]) >= step:
            ext.append(ref)
            way, ref = -way, i
    ext.append(n - 1)
    if len(ext) < 5:
        return best, where
    turn = np.zeros(n)
    swing = np.empty_like(turn)
    # With stride floor(count / probes), fewer than 2*probes right
    # endpoints are visited. Keep one measured trend per endpoint.
    probes = 24
    prior = np.empty((2 * probes, 5))
    packed = s.dtype == k.dtype == np.dtype(np.float64)
    if packed:
        arc, bend, angle, slope, nets = np.empty((5, 2 * probes))
    nested = packed
    # Pad both integrated trends before pruning. Each expanded basis
    # has absolute coefficient sum <= 2.5 and fewer than 20 operations
    # per term. Allow for subtraction and conversion to Bernstein form
    # too, with an absolute floor for subnormal intermediates.
    fp = np.finfo(np.float64)
    guard = 128 * fp.eps
    floor = fp.tiny / fp.eps
    for i in range(1, n):
        nested = nested and s[i] >= s[i-1]
        turn[i] = turn[i-1] + 0.5 * (k[i] + k[i-1]) * (s[i] - s[i-1])
    block = 0
    chords = (0., 0., 0.)
    blocks = None
    form_first = False
    for c in range(2, len(ext) - 2):
        left, mid, right = ext[c-1], ext[c], ext[c+1]
        wide = s[right] - s[left]
        if abs(k[mid]) * min(s[mid] - s[left], s[right] - s[mid]) < eps:
            continue
        if lap and abs(turn[right] - turn[left]) >= abs(turn[lap]) / 4:
            continue
        if max(abs(k[mid] - k[left]), abs(k[mid] - k[right])) * wide < eps:
            continue
        first, last = left, right
        while first > 1 and s[left] - s[first] < wide:
            first -= 1
        while last < n - 2 and s[last] - s[right] < wide:
            last += 1
        # Visit the same endpoints longest first on both sides. All
        # windows here mark the same centre, preserving tie order.
        stride = max(1, (last - right) // probes)
        end = last - (last - right - 1) % stride
        starts = max(1, (left - first) // probes)
        begin = first + (left - 1 - first) % starts
        ends = range(end, right, -stride)
        if begin >= left or end > n - 2:
            continue
        # Each right endpoint is shared by every left endpoint at this
        # centre. Gather once, including the slope across its neighbours.
        for j, b in enumerate(ends):
            prior[j, 0] = 0.
            if packed:
                arc[j], bend[j], angle[j] = s[b], k[b], turn[b]
                slope[j] = (k[b+1] - k[b-1]) / (s[b+1] - s[b-1])
        for a in range(begin, left, starts):
            da = (k[a+1] - k[a-1]) / (s[a+1] - s[a-1])
            # Net turn is independent of the best score and prior trends.
            # Evaluate it on contiguous rows, then visit survivors in order.
            if packed:
                for j in range(len(ends)):
                    w = arc[j] - s[a]
                    nets[j] = net_turn(angle[j] - turn[a], w, k[a], bend[j], da, slope[j])
            span = cubic = lower = higher = 0.0
            for j, b in enumerate(ends):
                if packed:
                    net, db = nets[j], slope[j]
                else:
                    # Preserve the original precision of the endpoint arithmetic.
                    w = s[b] - s[a]
                    db = (k[b+1] - k[b-1]) / (s[b+1] - s[b-1])
                    net = net_turn(turn[b] - turn[a], w, k[a], k[b], da, db)
                if abs(net) >= eps:
                    continue
                w = s[b] - s[a]
                # Relative to the last measured window starting at a,
                # the change in residual turn is a quartic with value,
                # slope and second derivative zero at a. In the shorter
                # window its Bernstein controls are 0, 0, 0, d3/4, jump.
                # At b the new swing equals net up to rounding. The
                # old one is still in the scratch row.
                unit = max(1.0, w)
                scale = unit * (abs(k[a]) + abs(k[b]) + unit * (abs(da) + abs(db) + floor))
                safe = nested and w > 0 and scale < fp.max / 128
                c3 = (k[b] - k[a]) - w * (2*da + db) / 3 if safe else 0.
                if safe and span > 0:
                    ratio = w / span
                    d3 = w * (ratio*ratio*cubic - c3)
                    jump = net - swing[b]
                    lo = lower + min(0., d3 / 4, jump)
                    hi = higher + max(0., d3 / 4, jump)
                    if 2 * (min(-lo, hi) + guard * scale) - abs(net) <= best:
                        continue
                # Screen the remaining windows with the same integral in
                # Horner form. Keep t in [0, 1] up to rounding, with a
                # normal reciprocal. The four coefficients have the same
                # absolute sum bound as the expanded basis. Allow twice
                # the padding since a shorter window can reuse both
                # these extrema and an interior swing as its endpoint.
                checked_form = False
                if safe and fp.tiny <= w <= 1. / fp.tiny:
                    c4 = (k[a] - k[b]) / 2 + w * (da + db) / 4
                    # From b towards a, subtract net to give both
                    # residuals zero at b. The reversed trend has cubic
                    # and quartic coefficients c3 + 4*c4 and -c4.
                    # Its integral adds to the residual in this direction.
                    reverse = c3 + 4*c4
                    if prior[j, 0] > 0:
                        ratio = w / prior[j, 0]
                        d3 = w * (reverse - ratio*ratio*prior[j, 1])
                        d4 = w * (ratio*ratio*ratio*prior[j, 2] - c4)
                        lo = prior[j, 3] + net + min(0., d3 / 4, d3 + d4)
                        hi = prior[j, 4] + net + max(0., d3 / 4, d3 + d4)
                        if 2 * (min(-lo, hi) + guard * (scale + abs(net))) - abs(net) <= best:
                            continue
                    inv = 1. / w
                    c2 = w * da / 2
                    # On spans longer than the nominal number of trial
                    # windows per centre, balance block size and count
                    # to screen long windows in O(sqrt(n)) after one scan.
                    if b - a > probes * probes:
                        if not block:
                            block = int(np.sqrt(n))
                            chords = _turn_chords(s, turn, block)
                        if _chord_loses(s, turn, block, chords, a, b, w, k[a],
                                        c2, c3, c4, scale, net, best):
                            continue
                    # Reject before overwriting swing: a shorter window
                    # may still need the previous trend at its endpoint.
                    if b - a >= _FORM_MIN_SPAN and np.isfinite(turn[-1]):
                        # A lower bound on the added range can also settle
                        # the comparison. Still measure the actual swing,
                        # offset and winner in the original order.
                        lobes = (left, mid, right)
                        checked_form = _added_dominates(k, s, a, b, w, da, db, lobes, 2 * guard * scale)
                        if not checked_form:
                            if blocks is None:
                                blocks = _curvature_blocks(k)
                            if _form_dominates(k, s, blocks, a, b, w, da, db, lobes):
                                continue
                    for i in range(a + 1, b + 1):
                        t = (s[i] - s[a]) * inv
                        swing[i] = turn[i] - turn[a] - w*t * (k[a] + t * (c2 + t * (c3 + t*c4)))
                    low, high = _swing_range(swing, a + 1, b + 1)
                    margin = 2 * guard * (scale + max(-low, high))
                    prior[j, 0], prior[j, 1], prior[j, 2] = w, reverse, c4
                    prior[j, 3], prior[j, 4] = low - net - margin, high - net + margin
                    # Overlapping windows often lose to the same form.
                    # If it just won, compare curvature before expanding
                    # the integral. A loss still leaves the padded Horner
                    # range available to shorter windows.
                    if (2 * (min(-low, high) + margin) - abs(net) <= best
                            or (form_first and not checked_form and _bump_is_form(k, s, a, b, w, da, db))):
                        span, cubic, lower, higher = w, c3, low - margin, high + margin
                        continue
                    checked_form = checked_form or form_first
                    form_first = False
                # A possible winner needs the original rounding, even on ties.
                # Evaluate the turn left by the cubic at independent
                # stations so the compiler can vectorize this pass.
                for i in range(a + 1, b + 1):
                    t = (s[i] - s[a]) / w
                    t2, t3, t4 = t*t, t*t*t, t*t*t*t
                    swing[i] = turn[i] - turn[a] - w * (k[a] * (t - t3 + 0.5*t4) + k[b] * (t3 - 0.5*t4)
                                                        + w * (da * (0.5*t2 - 2*t3/3 + 0.25*t4) + db * (0.25*t4 - t3/3)))
                # The offset penalty can only reduce the swing. Keep
                # the first winner on ties, even below the grade limit.
                low, high = _swing_range(swing, a + 1, b + 1)
                span = 0.0
                if safe:
                    margin = guard * (scale + max(-low, high))
                    span, cubic, lower, higher = w, c3, low - margin, high + margin
                upper = 2 * min(-low, high) - abs(net)
                if w > 0 and upper <= best:
                    continue
                offset = before = 0.0
                for i in range(a + 1, b + 1):
                    offset += 0.5 * (swing[i] + before) * (s[i] - s[i-1])
                    before = swing[i]
                value = upper - 2 * abs(offset) / w
                if not value > best:
                    continue
                if not checked_form and _bump_is_form(k, s, a, b, w, da, db):
                    form_first = True
                    continue
                best, where = value, mid
    return best, where


@njit(cache=True)
def _worst_bump(K, speed, steps, closed, eps, best=0.0, stop_at=np.inf):
    """`_bump` over the rows of a comb grid: (rad, row, station). A trimmed
    row is read stretch by stretch, a closed one with its first half again
    after its end, so that a bump at the seam is whole. Return (best, 0, 0)
    unless a row strictly beats the previous direction's score. A veto
    can stop at the first winning stretch that reaches stop_at."""
    row = at = 0
    n = K.shape[1]
    # A strong bump near either edge can rule out windows farther in.
    # Visit every row once, alternating between the two ends.
    for scan in range(len(K)):
        r = scan // 2 if scan % 2 == 0 else len(K) - 1 - scan // 2
        # As in _stretches, start a cut ring just after a gap. The
        # repeated seam station is neither a break nor an extra sample.
        loop = closed[r]
        shift = 0
        m = n
        if loop:
            m = n - 1
            for j in range(m):
                if np.isnan(K[r, j]):
                    shift = j + 1
                    break
            if not shift:
                m += n // 2
        whole = loop and not shift
        k = np.empty(m)
        for i in range(m):
            k[i] = K[r, (shift + i) % (n - 1)] if loop else K[r, i]
        start = 0
        for stop in range(m + 1):
            if stop < m and not np.isnan(k[stop]):
                continue
            if stop - start >= 5:
                part = np.empty(stop - start)
                part[0] = 0.0
                for i in range(1, len(part)):
                    # Take the original outgoing interval, including
                    # its own speed at the far end of the closing leg.
                    j = (shift + start + i - 1) % (n - 1) if loop else start + i - 1
                    part[i] = part[i-1] + 0.5 * (speed[r, j] + speed[r, j + 1]) * steps[j]
                # An earlier row wins an exact tie. Lower the strict
                # cutoff by one float only until that row has won, so
                # later stretches cannot displace its first marker.
                cutoff = np.nextafter(best, -np.inf) if r < row else best
                value, i = _bump(k[start:stop], part, eps, n - 1 if whole else 0, cutoff)
                if value > cutoff:
                    best, row, at = value, r, (shift + start + i) % (n - 1) if loop else start + i
                    if stop_at != np.inf and value >= stop_at:
                        return best, row, at
            start = stop + 1
    return best, row, at


def _visible_panel_bump(face):
    """Prove a default comb failure, or defer to the full face report.

    Any positive bump on a coarse grid means the report either fails
    there (turns or bump) or checks the next grid. A fine-grid witness
    alone is insufficient: every preceding grid needs a positive bump.
    """
    if not hasattr(_regular_comb_grid, "py_func") or not _jit_errors_ok():
        return False
    panel = _single_panel(face)
    if panel is None or not panel.rectangle:
        return False
    e = panel.evaluator
    if not isinstance(e, _BSplineFace) or e.rational or e.wrap is not None:
        return False
    eps = np.radians(KINK_DEG)
    factor = 1
    while factor <= _BUMP_REFINEMENT:
        axes = _comb_stations(panel, factor * MIN_STATIONS, factor * SPAN_STATIONS)
        g = len(axes[0])
        # Use exactly the report's products. Leave strip evaluation,
        # singular limits and possible closed sections to the grader.
        if _report_needs_strips(e, g, g):
            return False
        D, combs, _ = _report_grid(e, *axes)
        if combs is None:
            return False
        # On the last grid only a visible bump matters. The search
        # beats its cutoff strictly, so include equality at the limit.
        last = factor == _BUMP_REFINEMENT
        cutoff = np.nextafter(eps, 0.) if last else 0.
        for ax, (speed, curvature) in enumerate(combs):
            points = D[0, 0].reshape(g, g, 3).swapaxes(ax, 1)
            closed = np.linalg.norm(points[:, 0] - points[:, -1], axis=1) <= CLASSES["A"]["G0"]
            if closed.any():
                return False
            K = curvature.reshape(g, g).swapaxes(ax, 1)
            SP = np.ascontiguousarray(speed.reshape(g, g).swapaxes(ax, 1))
            value, _, _ = _worst_bump(K, SP, np.diff(axes[ax]), closed, eps, cutoff, eps if last else 0.)
            if value >= eps:
                return np.degrees(value) >= KINK_DEG
            if not last and value > 0:
                break
        else:
            return False
        factor *= 2
    return False


def _open_comb_peak(K, seg, eps, *, bracket=False, stop_on_excess=False):
    """Maximum turn count on a finite, unmasked grid of open sections.

    A pass/fail screen can stop at the first confirmed excess. Raw
    turns alone cannot reject a section split by a straight rest.
    """
    K, ds, active = _open_rows(K, seg, eps)
    peak, revisit = _count_open_rows(K, ds, active, eps, EXTREMA_OPEN, bracket)
    # Equal counts can still put a rest in different places.
    walk = _compiled_open_turns if revisit and _jit_errors_ok() else _open_turns
    for r, alternate in revisit:
        peak = max(peak, len(walk(K[r], ds[r], eps, alternate)))
        if stop_on_excess and peak > EXTREMA_OPEN:
            break
    return peak


@njit(cache=True)
def _walk_trimmed_rows(K, ds, eps, limit, checks_only):
    """Count usable stretches and keep the first largest turn count in grid order."""
    sections = peak = infl = 0
    row = left = right = marker = 0
    for r in range(len(K)):
        start = 0
        for stop in range(K.shape[1] + 1):
            if stop < K.shape[1] and not np.isnan(K[r, stop]):
                continue
            if stop - start >= 3:
                sections += 1
                count, _ = _scan_turns(K[r, start:stop], ds[r, start:stop-1], eps, False, None)
                if count > limit:
                    return None  # a straight rest can split the ripple
                if count > peak:
                    peak = count
                    row, left, right = r, start, stop
                if not checks_only:
                    changes = 0
                    for i in range(start, stop-1):
                        a, b = K[r, i], K[r, i+1]
                        if (a < 0 < b or b < 0 < a) and max(abs(a), abs(b)) * ds[r, i] >= eps:
                            changes += 1
                    infl = max(infl, changes)
            start = stop + 1
    if peak:
        # Only the first winning stretch needs a diagnostic point.
        turns = _turns(K[row, left:right], ds[row, left:right-1], eps)
        marker = left + turns[peak // 2]
    return sections, peak, row, left, right, marker, infl


def _trimmed_comb_peak(K, seg, eps, checks_only):
    """Summarise open sections, or defer to the individual walks."""
    K = np.ascontiguousarray(K)
    ds = np.ascontiguousarray(seg[:, :-1])
    result = _walk_trimmed_rows(K, ds, eps, EXTREMA_OPEN, checks_only)
    if result is None:
        return None
    sections, peak, row, start, stop, marker, infl = result
    if peak:
        # The range test can only remove turns. If the first winner
        # survives NumPy's original sum, no later stretch can displace it.
        k = K[row, start:stop]
        if not (k.max() - k.min()) * ds[row, start:stop-1].sum() >= eps:
            return None
    return sections, peak, row, marker, infl


def _trimmed_open_sections(K, ds, eps, checks_only, walk):
    """Walk contiguous slices between trim gaps or singular samples."""
    # False at both ends pairs each start with its exclusive stop in the
    # same row. A prefix count gives just the intervals inside each slice.
    rows, cols = np.nonzero(np.diff(~np.isnan(K), axis=1, prepend=False, append=False))
    if not checks_only:
        counts = np.zeros(K.shape, dtype=np.intp)
        np.cumsum(_inflection_mask(K, ds, eps), axis=1, out=counts[:, 1:])
    for r, start, stop in zip(rows[::2].tolist(), cols[::2].tolist(), cols[1::2].tolist()):
        if stop - start < 3:
            continue
        k, lengths = K[r, start:stop], ds[r, start:stop - 1]
        turns = walk(k, lengths, eps)
        # Only a nonempty result needs the original NumPy range test.
        # Keep its exact reduction order even at the angular threshold.
        if turns and not (k.max() - k.min()) * lengths.sum() >= eps:
            turns = []
        infl = 0 if checks_only else int(counts[r, stop - 1] - counts[r, start])
        yield r, False, [start + t for t in turns], infl


def _comb_sections(K, seg, closed, eps, checks_only):
    """Yield row, closure, original turn indices and inflections per usable stretch.

    Complete open grids have one stretch per row. Batch the range test
    and sign changes, retaining the same arclength walk for each turn.
    Open trims stay in row order. A loop may wrap across the seam.
    """
    if not closed.any():
        walk = _compiled_open_turns if _jit_errors_ok() else _open_turns
        if np.isnan(K).any():
            K = np.ascontiguousarray(K)
            ds = np.ascontiguousarray(seg[:, :-1])
            yield from _trimmed_open_sections(K, ds, eps, checks_only, walk)
            return
        K, ds, active = _open_rows(K, seg, eps)
        if not checks_only:
            inflections = _inflection_mask(K, ds, eps).sum(axis=1)
        for r, enabled in enumerate(active):
            turns = walk(K[r], ds[r], eps) if enabled else []
            yield r, False, turns, 0 if checks_only else int(inflections[r])
        return

    for r, mask in enumerate(~np.isnan(K)):
        for idx, loop in _stretches(mask, closed[r]):
            if len(idx) < 3:
                continue
            k = K[r, idx]
            ds = seg[r, idx if loop else idx[:-1]]
            turns = []
            if (k.max() - k.min()) * ds.sum() >= eps:
                turns = _turns_closed(k, ds, eps) if loop else _open_turns(k, ds, eps)
            infl = 0
            if not checks_only:
                infl = int(_inflection_mask(np.r_[k, k[:1]] if loop else k, ds, eps).sum())
            yield r, loop, idx[turns], infl


def _stretches(mask, closed):
    """Yield each unbroken run of samples and whether it forms a full loop.
    A closed iso-curve repeats its first sample at the end. Start after a
    gap when trimmed so a run spanning the seam stays together.
    """
    if closed:
        mask = mask[:-1]
    order = np.arange(len(mask))
    if mask.all():
        yield order, closed
        return
    if closed:
        order = (int(np.argmin(mask)) + 1 + order) % len(mask)
        mask = mask[order]
    start = None
    for i, keep in enumerate(mask):
        if keep and start is None:
            start = i
        elif not keep and start is not None:
            yield order[start:i], False
            start = None
    if start is not None:
        yield order[start:], False


def _uv_rectangle(face, u0, u1, v0, v1):
    """Skip point classification only if four straight pcurves coincide
    exactly with the four sides of the UV box. Extra trims, holes and
    uncertain corners all fall back to the classifier."""
    from OCP.BRep import BRep_Tool
    from OCP.Geom2d import Geom2d_Line, Geom2d_BSplineCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    sides = {(u0, u0, v0, v1), (u1, u1, v0, v1), (u0, u1, v0, v0), (u0, u1, v1, v1)}
    it = TopExp_Explorer(face, TopAbs_EDGE)
    while it.More():
        edge = TopoDS.Edge(it.Current())
        curve = BRep_Tool.CurveOnSurface_s(edge, face, 0., 0.)
        # STEP can encode a reversed side as a single linear spline.
        # Require its whole clamped span before testing the exact corners.
        limits = BRep_Tool.Range_s(edge, face)
        if isinstance(curve, Geom2d_BSplineCurve):
            if (curve.Degree() != 1 or curve.NbPoles() != 2 or curve.NbKnots() != 2
                    or curve.IsPeriodic() or curve.IsRational()
                    or limits != (curve.FirstParameter(), curve.LastParameter())):
                return False
        elif not isinstance(curve, Geom2d_Line):
            return False
        a, b = (curve.Value(t) for t in limits)
        side = (*sorted((a.X(), b.X())), *sorted((a.Y(), b.Y())))
        if side not in sides:
            return False
        sides.remove(side)
        it.Next()
    # Confirm that the face keeps the interior, not its complement.
    return not sides and _inside(face, [((u0 + u1) / 2, (v0 + v1) / 2)])[0]


def _plane_grid(face, evaluator, us, vs):
    """Find a measurable patch on a narrow native plane, without
    accepting isolated hits or sampling the plane beyond the trim."""
    from OCP.BRepClass3d import BRepClass3d_SolidExplorer
    from OCP.Precision import Precision
    from OCP.gp import gp_Pnt
    point = gp_Pnt()
    if not BRepClass3d_SolidExplorer.FindAPointInTheFace_s(face, point, .5):
        return None
    p = np.array(point.Coord()) - evaluator.origin
    centre = np.array([p @ evaluator.x, p @ evaluator.y])
    half = min(np.ptp(us), np.ptp(vs)) * .5
    g = len(us)
    offsets = np.array([[x, y] for x in (-1., 0., 1.) for y in (-1., 0., 1.)])
    while 2*half > (g-1)*Precision.Confusion_s():
        if _inside(face, centre + half*offsets).all():
            t = np.linspace(-half, half, g)
            u, v = centre[0] + t, centre[1] + t
            uv = np.column_stack([np.repeat(u, g), np.tile(v, g)])
            mask = _inside(face, uv)
            if mask.all():
                return u, v, uv, mask
        half *= .5
    return None


_UV_TOL = 1e-9     # parameter-space tolerance of the OpenCascade classifier


def _trim_boxes(face, samples, *, lines_only=False):
    """Reuse a wire walk on one unchanged face, never a classification."""
    panel = face if isinstance(face, _CombFace) else None
    if panel is not None and panel.trim_boxes is not None and samples >= panel.trim_boxes[0]:
        bounds = panel.trim_boxes[1]
        return None if lines_only and not bounds[1] else bounds
    return _spline_boxes(face, samples, lines_only=lines_only)


def _spline_inside(face, uv, us, vs):
    """Classify a grid using the unchanged face's own trim curves."""
    bounds = _trim_boxes(face, len(uv))
    if bounds is None:
        return _inside(face, uv)
    segments, straight, _ = bounds
    classify = _line_runs if straight else _inside_runs
    return classify(face, uv, us, vs, segments[:, 0], segments[:, 1])


def _spline_boxes(face, samples, *, lines_only=False, affine_extensions=False,
                  polynomial_extensions=False, envelope=None):
    """Bound the UV trims of a nonperiodic spline, or request a pointwise test.

    A line lies in its endpoint box and a polynomial B-spline in its
    control hull. Use the whole hull even on a subinterval. Check the
    wire order and UV closure independently of any source mesh. A shared
    3D vertex can bridge a UV gap larger than the classifier tolerance.
    Return the largest gap on each axis for spatial error accounting.
    Only the outer envelope can use a wider, physically verified
    bridge. It retains all four gap corners and the paired control
    points. This result cannot classify UV sites and is never cached.
    Checked against pointwise OCCT on reimported Carrera panels.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.Geom2d import Geom2d_Line, Geom2d_BSplineCurve
    from OCP.TopAbs import TopAbs_WIRE, TopAbs_REVERSED, TopAbs_FORWARD
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    panel = face if isinstance(face, _CombFace) else None
    if panel is not None:
        face = panel.face
    wires = []
    it = TopExp_Explorer(face, TopAbs_WIRE)
    while it.More():
        wires.append(TopoDS.Wire(it.Current()))
        it.Next()
    # Avoid extracting two endpoints per edge on a smaller grid.
    required = 2*sum(w.NbChildren() for w in wires) + 1
    if not wires or len(wires) != face.NbChildren() or samples < required:
        return None
    segments, hulls = [], []
    gap = np.zeros(2)
    for wire in wires:
        path, edges = [], []
        previous_hulls = len(hulls)
        walk = BRepTools_WireExplorer(wire)
        while walk.More():
            edge = walk.Current()
            curve = BRep_Tool.CurveOnSurface_s(edge, face, 0., 0.)
            if not isinstance(curve, (Geom2d_Line, Geom2d_BSplineCurve)):
                return None
            a, b = BRep_Tool.Range_s(edge, face)
            if isinstance(curve, Geom2d_BSplineCurve):
                n_poles = curve.NbPoles()
                required = max(required, n_poles + 1)
                if lines_only or curve.IsPeriodic() or curve.IsRational() or samples < required:
                    return None
                outside = a < curve.FirstParameter() or b > curve.LastParameter()
                # A single affine span is enclosed by the endpoints
                # below. Curved extensions need their own control hull.
                if outside and polynomial_extensions and n_poles > 2:
                    poles = _pcurve_spans(curve, a, b)
                    if poles is None:
                        return None
                elif outside and not (affine_extensions and curve.Degree() == 1
                                     and n_poles == 2 and curve.NbKnots() == 2):
                    return None
                else:
                    poles = np.array([curve.Pole(i+1).Coord() for i in range(n_poles)])
                if envelope is not None:
                    required += len(poles)
                    if required > samples:
                        return None
                    hulls.append(poles)
                else:
                    hulls.append((poles.min(axis=0), poles.max(axis=0)))
            if edge.Orientation() == TopAbs_REVERSED:
                a, b = b, a
            elif edge.Orientation() != TopAbs_FORWARD:
                return None
            path.append((curve.Value(a).Coord(), curve.Value(b).Coord()))
            if envelope is not None:
                edges.append(edge)
            walk.Next()
        # WireExplorer can stop before covering every edge.
        if not path or len(path) != wire.NbChildren():
            return None
        ends = np.asarray(path)
        # Close the loop once for the gap, perimeter and signed area.
        starts = _wire_ring(ends[:, 0])
        delta = np.abs(ends[:, 1] - starts[2:])
        gap = np.maximum(gap, delta.max(axis=0))
        if np.any(gap > _UV_TOL):
            if envelope is None or not BRep_Tool.IsClosed_s(wire):
                return None
            bounds = BRep_Tool.Surface_s(face).Bounds()
            for i in np.flatnonzero((delta > _UV_TOL).any(axis=1)):
                j = (i+1) % len(path)
                if not _trim_bridge(envelope, bounds, edges[i], edges[j], ends[i, 1], ends[j, 0]):
                    return None
        if len(hulls) == previous_hulls and not _resolved_line_loop(starts):
            return None
        segments.append(ends)
    if envelope is not None:
        for ends in segments:
            hulls.append(ends.reshape(-1, 2))
            if gap.any():
                x, y = np.roll(ends[:, 1], 1, axis=0).T
                hulls.extend((np.column_stack((x, ends[:, 0, 1])), np.column_stack((ends[:, 0, 0], y))))
        points = np.vstack(hulls)
        return points if np.isfinite(points).all() else None
    if hulls:
        segments.append(np.asarray(hulls))
    bounds = segments[0] if len(segments) == 1 else np.concatenate(segments)
    if not np.isfinite(bounds).all():
        return None
    # Only the validated pcurves of this face can establish a straight
    # outline on readback. Keep the wider brackets for spline hulls
    # and for coordinates outside the unit panel domain.
    straight = not hulls and bounds.min() >= -_UV_TOL and bounds.max() <= 1 + _UV_TOL
    result = bounds, straight, gap
    if panel is not None and not (affine_extensions or polynomial_extensions):
        # A smaller grid can reuse this strict walk exactly when it
        # could afford every endpoint and each individual spline hull.
        # Keep the original budget for an out-of-domain line loop.
        # It cannot be served as a cached lines_only result.
        panel.trim_boxes = (required if straight or hulls else samples), result
    return result


def _wire_ring(loop):
    """Pad once so previous and next wire vertices are contiguous slices."""
    return np.concatenate((loop[-1:], loop, loop[:1]))


def _resolved_line_loop(ring):
    """Can the classifier resolve the orientation of this straight wire?"""
    from OCP.Precision import Precision

    # IntTools_FClass2d can switch the entire face to a different
    # classifier if even one UV polygon falls below SquareConfusion.
    # Allow for endpoint uncertainty around the perimeter as well.
    # An uncertain wire needs a pointwise check, even outside its box.
    # Keep the closing edge first in the perimeter sum and last in
    # the area sum, including for wires close to the resolution limit.
    perimeter = np.abs(ring[1:-1] - ring[:-2]).sum()
    x, y = (ring[1:] - ring[1]).T
    area = .5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
    return abs(area) > Precision.SquareConfusion_s() + 2 * _UV_TOL * perimeter


def _panel_inside(face, uv, us, vs, loops):
    """Classify the straight UV segments just supplied to trim_panel."""
    rings = [_wire_ring(loop) for loop in loops]
    if not all(_resolved_line_loop(ring) for ring in rings):
        return _inside(face, uv)
    start = np.concatenate(loops)
    end = np.concatenate([ring[2:] for ring in rings])
    return _line_runs(face, uv, us, vs, start, end)


@njit(cache=True)
def _line_barriers(us, vs, start, end, left, right, bottom, top, tol):
    """Mark intervals from the preceding V station that can meet a trim."""
    blocked = np.zeros((len(us), len(vs)), np.bool_)
    blocked[:, 0] = True
    for k in range(len(start)):
        x, y = start[k]
        dx, dy = end[k, 0] - x, end[k, 1] - y
        # Bound the change in the signed cross product over a tolerance
        # square. A gap strictly on one side of the line is clear even
        # within the segment box. No division by a near-zero slope.
        margin = tol * (abs(dx) + abs(dy))
        first = max(1, bottom[k])
        last = min(len(vs), top[k] + 1)
        for i in range(left[k], right[k]):
            offset = dy * (us[i] - x)
            previous = dx * (vs[first-1] - y) - offset
            for j in range(first, last):
                current = dx * (vs[j] - y) - offset
                if min(previous, current) <= margin and max(previous, current) >= -margin:
                    blocked[i, j] = True
                previous = current
    return blocked


@njit(cache=True)
def _line_seeds(blocked_u, blocked_v):
    """Map each uninterrupted V run to one OCCT query, in this row or earlier."""
    m, n = blocked_v.shape
    labels = np.empty((m, n), np.intp)
    seeds = []
    for i in range(m):
        j = 0
        while j < n:
            first = j
            label = -1
            # A diagonal trim can block both intervals into the first
            # station. Any clear U interval later in the same run still
            # connects the entire run to the previous row.
            while True:
                if not blocked_u[i, j]:
                    label = labels[i-1, j]
                j += 1
                if j == n or blocked_v[i, j]:
                    break
            if label < 0:
                label = len(seeds)
                seeds.append(i*n + first)
            labels[i, first:j] = label
    return np.asarray(seeds, dtype=np.intp), labels.ravel()


def _line_runs(face, uv, us, vs, start, end):
    """Share an OCCT classification across a clear rectangle or linked runs."""
    # In the unit panel domain allow one extra UV tolerance for rounding
    # the far endpoint of an OCCT line from its direction and length.
    # This expands only the query set, never the classifier tolerance.
    tol = 2 * _UV_TOL
    lo = np.minimum(start, end) - tol
    hi = np.maximum(start, end) + tol
    left = np.searchsorted(us, lo[:, 0])
    right = np.searchsorted(us, hi[:, 0], side="right")
    bottom = np.searchsorted(vs, lo[:, 1])
    top = np.searchsorted(vs, hi[:, 1], side="right")
    # A cell-centred grid can miss every trim box. On endpoint grids
    # the perimeter often meets the wire but the whole interior is
    # clear. Test the closed rectangle, including gaps between sites.
    m, n = len(us), len(vs)
    if m >= 3 and n >= 3 and ((right <= 1) | (left >= m-1) | (top <= 1) | (bottom >= n-1)).all():
        if ((right == 0) | (left == m) | (top == 0) | (bottom == n)).all():
            return np.full(m*n, _inside(face, [uv[0]])[0])
        # Ask OCCT at each perimeter site and at one interior seed.
        # Even an entirely clear interior can be inside a hole.
        mask = np.ones((m, n), bool)
        mask[1:-1, 1:-1] = False
        mask[1, 1] = True
        seeds = np.flatnonzero(mask)
        mask.ravel()[seeds] = _inside(face, uv[seeds])
        mask[1:-1, 1:-1] = mask[1, 1]
        return mask.ravel()
    blocked_v = _line_barriers(us, vs, start, end, left, right, bottom, top, tol)
    blocked_u = _line_barriers(vs, us, start[:, ::-1], end[:, ::-1], bottom, top, left, right, tol).T
    seeds, labels = _line_seeds(blocked_u, blocked_v)
    return _inside(face, uv[seeds])[labels]


def _inside_runs(face, uv, us, vs, start, end):
    """Query OCCT at all stations in or bracketing each trim box and
    once per intervening run, including around sub-grid holes."""
    near = np.zeros((len(us), len(vs)), bool)
    lo = np.minimum(start, end) - _UV_TOL
    hi = np.maximum(start, end) + _UV_TOL
    left = np.maximum(0, np.searchsorted(us, lo[:, 0]) - 1)
    right = np.searchsorted(us, hi[:, 0], side="right") + 1
    bottom = np.maximum(0, np.searchsorted(vs, lo[:, 1]) - 1)
    top = np.searchsorted(vs, hi[:, 1], side="right") + 1
    for a, b, c, d in zip(left, right, bottom, top):
        near[a:b, c:d] = True
    query = near.copy()
    query[:, 1:] |= near[:, :-1]
    return _classify_runs(face, uv, query)


def _classify_runs(face, uv, query):
    """Start each row afresh and propagate only across uninterrupted runs."""
    query[:, 0] = True
    samples = _inside(face, uv[query.ravel()])
    return samples[np.cumsum(query) - 1]


def _classifier(face):
    from OCP.IntTools import IntTools_FClass2d
    if isinstance(face, _CombFace):
        if face.classifier is None:
            face.classifier = IntTools_FClass2d(face.face, _UV_TOL)
        return face.classifier
    return IntTools_FClass2d(face, _UV_TOL)


def _inside(face, uv):
    """Which (u, v) lie on the face (inside its outline or on it), by
    OpenCascade's 2D classifier."""
    return _classify_points(_classifier(face), uv)


def _classify_points(c, uv):
    from OCP.TopAbs import TopAbs_OUT
    from OCP.gp import gp_Pnt2d
    # Traverse two columns without constructing a NumPy row view per point.
    pairs = zip(*uv.T) if isinstance(uv, np.ndarray) and uv.ndim == 2 else uv
    return np.array([c.Perform(gp_Pnt2d(float(u), float(v))) != TopAbs_OUT for u, v in pairs], bool)


@njit(cache=True)
def _turns(k, ds, eps, bracket=False):
    """Samples of one iso-curve where its curvature turns and it matters:
    walk the samples, and call a turn only once the curvature has moved
    back by an amount whose turning (change in k times the arclength it
    took) is at least eps. The index is the extreme sample turned from."""
    return _turn_walk(k, ds, eps, bracket)[0]


@njit(cache=True)
def _turn_walk(k, ds, eps, bracket, confirmed=None):
    """Return turns and ambiguity. For each returned index i, optionally
    store the station that confirmed the reversal in confirmed[i]."""
    out = [i for i in range(0)]  # give Numba the index type before passing the list
    _, ambiguous = _scan_turns(k, ds, eps, bracket, out, confirmed=confirmed)
    return out, ambiguous


@njit(cache=True)
def _scan_turns(k, ds, eps, bracket, out, speed=None, confirmed=None):
    """Count turns, recording indices only for diagnostics and rest checks."""
    count = 0
    ambiguous = False
    direction = 0
    ref_k, ref_s, ref_i = k[0], 0.0, 0
    s = 0.0
    for i in range(1, len(k)):
        previous_s = s
        leg = ds[i - 1]
        if speed is not None:  # ds holds parameter widths shared by all sections
            leg = speed[i - 1] * leg
        s += leg
        dk = k[i] - ref_k
        if direction == 0:
            if abs(dk) * s >= eps:
                direction = 1 if dk > 0 else -1
                ref_k, ref_s, ref_i = k[i], s, i
            continue
        if (k[i] - ref_k) * direction > 0:
            ref_k, ref_s, ref_i = k[i], s, i
        elif abs(k[i] - ref_k) * max(s - ref_s, 1e-12) >= eps:
            count += 1
            if out is not None:
                out.append(ref_i)
            if confirmed is not None:
                confirmed[ref_i] = i
            direction = -direction
            # The distance factor can confirm a reversal just after
            # curvature has already turned back. In a second fitting
            # pass, seed the next leg at the more extreme end of that
            # interval. The ordinary walk always starts at confirmation.
            if (k[i-1] - k[i]) * direction > 0:
                ambiguous = True
                if bracket:
                    ref_k, ref_s, ref_i = k[i-1], previous_s, i-1
                    continue
            ref_k, ref_s, ref_i = k[i], s, i
    return count, ambiguous


def _turns_closed(k, ds, eps):
    """`_turns` round a closed iso-curve: k (n,) at its samples, ds (n,) the
    arclength from each to the next (the last to the first). A walk that
    starts somewhere has not yet turned there, so the seam would read as an
    end; this one starts at the largest curvature, goes round three times
    and keeps the turns made in the middle lap (the first lap only sets up
    where the walk is): every extremum once, wherever the seam is. Returns
    their indices into k, in order round the curve."""
    n = len(k)
    i0 = int(np.argmax(k))
    idx = (i0 + np.arange(3 * n + 1)) % n
    return sorted(int(idx[t]) for t in _turns(k[idx], ds[idx[:-1]], eps) if n <= t < 2 * n)


@register_jitable
def _turns_between_rests(k, ds, turns, eps):
    """Return the turns on the stretch with the most, so the marker
    lands on the ripple even when there are other bumps after a flat.
    A rest is a turn, with a turn either side, where the curve is
    straight by the measure `_turns` itself uses: its curvature there
    times the arclength to the nearer neighbouring turn is under eps (had
    it been exactly zero, the walk would not have told the difference). A
    section through two rounded corners with a flat between them (a
    rounded box, a remote's top from side to side) has three turns, a
    bump, the flat, a bump, and no wobble: its comb is two separate teeth
    with nothing between, and the face cut at the flat is two faces with
    one bump each. A ripple's dips are not straight (a sine over a flat
    dips as far below zero as it rises above; a wobble on a round stays
    curved), so it is cut nowhere and counted whole. Not told apart:
    bumps that each return to straight (ribs on a flat) read as form."""
    # Subtract stations accumulated from the origin. Summing each
    # leg afresh can move a rest across the strict angular threshold.
    s = np.concatenate((np.zeros(1), np.cumsum(ds)))
    left = right = start = 0
    for j in range(1, len(turns) - 1):
        t = turns[j]
        if abs(k[t]) * min(s[t] - s[turns[j - 1]], s[turns[j + 1]] - s[t]) < eps:
            if j - start > right - left:
                left, right = start, j
            start = j + 1
    # Slice only once and keep the first stretch on a tie.
    return turns[start:] if len(turns) - start > right - left else turns[left:right]


def _most_between_rests(k, ds, turns, eps):
    return len(_turns_between_rests(k, ds, turns, eps))


def _significant_extrema(k, ds, eps):
    """How many curvature extrema of one iso-curve matter (`_turns`)."""
    return len(_turns(k, ds, eps))


# ---- the grade ---------------------------------------------------------------

@njit(cache=True, inline="always")
def _delta3(q, p):
    return q[0]-p[0], q[1]-p[1], q[2]-p[2]


@njit(cache=True, error_model="numpy", boundscheck=True)
def _mesh_field_rows(V, F, N, operators, closest, t, thin, collapsed):
    """Read the three corners in place, keeping only the field shared by both combs."""
    S = np.empty((len(t), 3, 3))
    n = np.empty((len(t), 3))
    for i in range(len(t)):
        a, b, c = F[t[i]]
        p = V[a]
        if thin[t[i]] or collapsed[t[i]]:
            wa, wb, wc = _thin_weights(closest[i], p, V[b], V[c])
        else:
            u, v, w = _delta3(V[b], p), _delta3(V[c], p), _delta3(closest[i], p)
            d00, d01, d11 = _dot3(u, u), _dot3(u, v), _dot3(v, v)
            d20, d21 = _dot3(w, u), _dot3(w, v)
            den = max(d00*d11 - d01*d01, 1e-300)
            wb, wc = (d11*d20 - d01*d21) / den, (d00*d21 - d01*d20) / den
            if not (np.isfinite(den) and np.isfinite(wb) and np.isfinite(wc)):
                return None
            # Match the array calculation's clipping and summation order.
            wb, wc = min(max(wb, 0.), 1.), min(max(wc, 0.), 1.)
            wa = min(max(1. - wb - wc, 0.), 1.)
            total = wa + wb + wc
            wa, wb, wc = wa / total, wb / total, wc / total
        for j in range(3):
            n[i, j] = wa*N[a, j] + wb*N[b, j] + wc*N[c, j]
            for k in range(3):
                S[i, j, k] = wa*operators[a, j, k] + wb*operators[b, j, k] + wc*operators[c, j, k]
                if not np.isfinite(S[i, j, k]):
                    return None
        length = max(np.sqrt(_dot3(n[i], n[i])), 1e-300)
        if not np.isfinite(length):
            return None
        for j in range(3):
            n[i, j] /= length
    return S, n


def _add_at_corners(total, faces, values):
    """Accumulate each component with a one-dimensional indexed add.

    At shared vertices keep all first corners before second and third
    corners, even when incident triangles span several batches.
    """
    for indices in faces.T:
        for dest, src in zip(total.T, values.T, strict=True):
            np.add.at(dest, indices, src)


class MeshForm:
    """The normal curvature of a triangle mesh along given directions: the
    form a face is judged against (`face_metrics`). Each triangle's shape
    operator is the least-squares fit of its normals' change along its
    three edges, (n_j - n_i) . e = II e per edge (Rusinkiewicz 2004), so a
    mesh with exact normals (a subdivision limit mesh with its limit
    normals) gives its surface's curvature to the facet's size; the
    operators are averaged to the vertices by area and read linearly over
    the triangle selected by `_nearest` at its closest point. Checked
    on a sphere (1/R every way) and a cylinder (cos^2 of the angle to the
    section, over R), collinear segments and thin facets with known
    closest-point weights: tests/test_classa.py."""

    def __init__(self, V, F, N=None):
        from scipy.spatial import cKDTree
        from .surfacing import _probe_block_size, _probe_blocks

        V = np.asarray(V, float)
        F = np.asarray(F, np.int64)
        if N is None:
            fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            N = np.zeros_like(V)
            _add_at_corners(N, F, fn)
            del fn
        N = _unit(np.asarray(N, float))

        # Budget three normal differences, four triples of projections,
        # the 3x3 Gram matrix, right-hand side and solution per triangle.
        block = _probe_block_size((3*3 + 4*3 + 3*3 + 2*3) * V.itemsize)
        weighted = np.empty((len(F), 7))
        lengths = np.empty((len(F), 3))
        centres = np.empty((len(F), 3))
        self._thin = np.empty(len(F), bool)
        for rows in _probe_blocks(len(F), block):
            faces = F[rows]
            weighted[rows], lengths[rows], centres[rows] = self._facet_data(V[faces], N[faces])
            self._thin[rows] = ((2*weighted[rows, 6] <= _THIN * lengths[rows].max(axis=1)**2)
                                & (lengths[rows].min(axis=1) > 0.))

        # A crest needs three vertices. Take the median over all
        # three edges per triangle, including repeats across batches.
        self.resolution = float(np.median(lengths, overwrite_input=True))
        del lengths
        self._collapsed = weighted[:, 6] == 0.
        total = np.zeros((len(V), 7))
        _add_at_corners(total, F, weighted)
        del weighted
        total[:, :6] /= np.maximum(total[:, 6:], 1e-300)
        self.S = np.take(total, [[0, 1, 2], [1, 3, 4], [2, 4, 5]], axis=1)
        self.V, self.F, self.N = V, F, N
        self.tree = cKDTree(centres)
        self._grid = None

    @staticmethod
    def _facet_data(points, normals):
        """Area-weighted shape operators, edge lengths and centroids for one batch."""
        p, q, r = points.transpose(1, 0, 2)
        e = np.stack([r - q, p - r, q - p], 1)
        fn = np.cross(e[:, 2], -e[:, 1])
        twice_area = np.linalg.norm(fn, axis=1)
        fn /= np.maximum(twice_area[:, None], 1e-300)
        lengths = np.linalg.norm(e, axis=2)
        a = e[:, 2] / np.maximum(lengths[:, 2, None], 1e-300)
        b = np.cross(fn, a)
        # Release the solve workspace before expanding to world coordinates.
        L, M, Nn = MeshForm._fit_shape_operator(e, normals, a, b)
        # The ambient tensor is symmetric. Store xx, xy, xz, yy, yz, zz
        # and their common area weight until the vertex sums are complete.
        i, j = np.triu_indices(3)
        ai, aj, bi, bj = a[:, i], a[:, j], b[:, i], b[:, j]
        S = (L[:, None] * (ai * aj) + M[:, None] * (ai * bj + aj * bi)
             + Nn[:, None] * (bi * bj))
        area = 0.5 * twice_area[:, None]
        return np.column_stack((area * S, area)), lengths, points.mean(axis=1)

    @staticmethod
    def _fit_shape_operator(e, normals, a, b):
        """Fit the three independent coefficients in the local tangent frame."""
        u, v, w = normals.transpose(1, 0, 2)
        dn = np.stack([w - v, u - w, v - u], 1)
        eu, ev = np.einsum("tkj,tj->tk", e, a), np.einsum("tkj,tj->tk", e, b)
        du, dv = np.einsum("tkj,tj->tk", dn, a), np.einsum("tkj,tj->tk", dn, b)
        # The rows for (L, M, N) are [eu, ev, 0] followed by [0, eu, ev].
        # Assemble their normal equations without storing the six-row matrix.
        gram = np.zeros((len(e), 3, 3))
        gram[:, 0, 0] = _dot(eu, eu)
        gram[:, 1, 1] = gram[:, 2, 2] = _dot(ev, ev)
        gram[:, 0, 1] = gram[:, 1, 0] = gram[:, 1, 2] = gram[:, 2, 1] = _dot(eu, ev)
        rhs = np.column_stack((_dot(eu, du), _dot(ev, du), _dot(ev, dv)))
        # Only M occurs in all six rows. Append the last three products
        # in edge order to avoid rounding a second partial sum.
        for k in range(3):
            gram[:, 1, 1] += eu[:, k] * eu[:, k]
            rhs[:, 1] += eu[:, k] * dv[:, k]
        gram += 1e-12 * np.eye(3)
        return np.linalg.solve(gram, rhs[..., None])[..., 0].T

    def __call__(self, points, tangents):
        """Normal curvature along the unit `tangents` at `points` (1/mm;
        a sphere with outward normals reads +1/R)."""
        X = np.asarray(points, float).reshape(-1, 3)
        return self._field(*self._nearest(X))(tangents)

    def _sample(self, points, need_offset):
        """Resolve one face grid for both families of combs."""
        X = np.asarray(points, float).reshape(-1, 3)
        closest, t = self._nearest(X)
        offsets = self._offset(X, closest, t) if need_offset else None
        return self._field(closest, t), offsets

    def _interpolate(self, closest, t):
        from .surfacing import _BASIS_CACHE_MAX_ENTRY

        # At the operator gather the array path holds six XYZ vectors,
        # six Gram scalars, three weights and three 3x3 tensors per site.
        scratch = (6*3 + 6 + 3 + 3*9) * closest.itemsize * len(t)
        if (scratch > _BASIS_CACHE_MAX_ENTRY and hasattr(_mesh_field_rows, "py_func")
                and _jit_errors_ok()):
            field = _mesh_field_rows(self.V, self.F, self.N, self.S, closest, t, self._thin, self._collapsed)
            if field is not None:
                return field

        p0, p1, p2 = (self.V[self.F[t, k]] for k in range(3))
        # The plane projection can lie outside the triangle. Clipping
        # its weights would move the foot along a skew edge and make it
        # depend on vertex order. Clip only for roundoff at the true foot.
        v0, v1, v2 = p1 - p0, p2 - p0, closest - p0
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
        thin = np.flatnonzero(self._thin[t] | self._collapsed[t])
        den[thin] = 1.  # These rows use altitude weights below.
        wb = np.clip(np.c_[0.0 * den, (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den], 0, 1)
        wb[:, 0] = np.clip(1 - wb[:, 1] - wb[:, 2], 0, 1)
        wb /= wb.sum(1, keepdims=True)

        for i in thin:
            wb[i] = _thin_weights(closest[i], p0[i], p1[i], p2[i])
        S = np.einsum("tk,tkij->tij", wb, self.S[self.F[t]])
        n = np.einsum("tk,tkj->tj", wb, self.N[self.F[t]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        return S, n

    def _field(self, closest, t):
        """Interpolate once per site. Only the tangent projection depends on direction."""
        S, n = self._interpolate(closest, t)

        def along(tangents):
            T = np.asarray(tangents, float).reshape(-1, 3)
            Tt = T - np.einsum("ij,ij->i", T, n)[:, None] * n
            return np.einsum("ti,tij,tj->t", Tt, S, Tt) / np.maximum((Tt * Tt).sum(1), 1e-300)

        return along

    def offset(self, points):
        """Signed distance (mm, along the mesh normals) from the mesh to
        `points`, measured off the plane of the triangle selected by `_nearest`."""
        X = np.asarray(points, float).reshape(-1, 3)
        return self._offset(X, *self._nearest(X))

    def _offset_normals(self, t):
        """Orient each facet's plane using the sum of its corner normals."""
        p0, p1, p2 = (self.V[self.F[t, k]] for k in range(3))
        fn = np.cross(p1 - p0, p2 - p0)
        n = self.N[self.F[t]].sum(1)
        fn *= np.sign(np.einsum("ij,ij->i", fn, n))[:, None]
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
        return fn

    def _offset(self, X, C, t):
        # Build a lookup only when it at least halves the normal count.
        # Unselected facets must stay out of the plane calculation.
        if len(t) >= 2 * len(self.F):
            used = np.zeros(len(self.F), bool)
            used[t] = True
            ids = np.flatnonzero(used)
            planes = np.empty((len(self.F), 3))
            planes[ids] = self._offset_normals(ids)
            fn = planes[t]
        else:
            fn = self._offset_normals(t)
        return np.einsum("ij,ij->i", X - C, fn)

    @cached_property
    def _reach_trees(self):
        """Group by centroid reach as in sharp.mesh_distance. One large
        triangle must not widen the search over every small facet."""
        from scipy.spatial import cKDTree

        centres = self.tree.data
        reach = np.zeros(len(centres))
        for k in range(3):
            r = self.V[self.F[:, k]] - centres
            np.maximum(reach, _dot(r, r), out=reach)
        reach = np.sqrt(reach)
        bins = np.frexp(reach)[1]
        trees = []
        for key in np.unique(bins):
            faces = np.flatnonzero(bins == key)
            tree = self.tree if len(faces) == len(centres) else cKDTree(centres[faces])
            trees.append((tree, faces, reach[faces].max()))
        return trees

    def _project(self, X, t):
        from .fields import _closest_on_triangles

        a, b, c = self.V[self.F[t]].transpose(1, 0, 2)
        foot = _closest_on_triangles(X, a, b, c)

        # A repeated corner can give a zero-length edge a 0/0 parameter.
        # A collapsed triangle is its longest segment, possibly a point.
        bad = ~np.isfinite(foot).all(axis=1)
        if bad.any():
            p = self.V[self.F[t[bad]]]
            edges = np.roll(p, -1, axis=1) - p
            lengths = _dot(edges, edges)
            ix = np.arange(len(p)), lengths.argmax(axis=1)
            v, start, d = edges[ix], p[ix], lengths[ix]
            s = _dot(X[bad] - start, v) / np.where(d > 0, d, 1.)
            foot[bad] = start + np.clip(s, 0., 1.)[:, None]*v

        # Even finite minors can give a spurious interior point on a
        # nearly collinear triangle with three distinct corners.
        for i in np.flatnonzero(self._thin[t]):
            foot[i] = _thin_point(X[i], a[i], b[i], c[i])
        return foot

    def _candidates(self, X, upper):
        """Yield query and facet IDs together, sorted by query then facet within a block."""
        from .surfacing import _probe_block_size

        # Projection holds three corners, a query, five differences,
        # six dot products, three minors and the resulting point per pair.
        block = _probe_block_size((10*3 + 6 + 3) * X.itemsize)
        for tree, faces, reach in self._reach_trees:
            # The ball enclosing the corners encloses the whole facet.
            # A closer facet's centroid must be within upper + reach.
            with np.errstate(under="ignore"):  # one outward ULP even at zero reach
                radius = np.nextafter(upper + reach, np.inf)
            counts = tree.query_ball_point(X, radius, return_length=True)
            rows = np.flatnonzero(counts)
            ends = np.cumsum(counts[rows])
            first = 0
            while first < len(rows):
                base = ends[first-1] if first else 0
                stop = max(first+1, ends.searchsorted(base + block, side="right"))
                sites = rows[first:stop]
                hits = tree.query_ball_point(X[sites], radius[sites], return_sorted=True)
                first = stop
                if counts[sites[0]] > block:  # one site fills several blocks
                    for j in range(0, len(hits[0]), block):
                        t = faces[hits[0][j:j+block]]
                        yield np.full_like(t, sites[0]), t
                else:
                    yield np.repeat(sites, counts[sites]), faces[np.concatenate(hits)]

    def _nearest_numpy(self, X):
        """Exact triangle selection without the compiled grid."""
        # A centroid is on its triangle, giving an initial upper bound.
        upper, _ = self.tree.query(X)
        n = len(self.F)
        best = np.full(len(X), 2*n, np.int64)
        closest = np.empty(X.shape)
        dist2 = np.full(len(X), np.inf)
        for q, t in self._candidates(X, upper):
            points = X[q]
            foot = self._project(points, t)
            v = points - foot
            d = _dot(v, v)
            # Rank only at the minimum distance. Prefer a plane as in
            # the grid, keeping the NumPy path's face-index tie break.
            best[q[d < dist2[q]]] = 2*n
            np.minimum.at(dist2, q, d)
            take = np.flatnonzero(d == dist2[q])
            if len(take):
                sites, faces = q[take], t[take]
                rank = faces + n*self._collapsed[faces]
                np.minimum.at(best, sites, rank)
                keep = take[rank == best[sites]]
                closest[q[keep]] = foot[keep]
        if not np.isfinite(dist2).all():
            raise ValueError("no finite closest point on the reference mesh")
        return closest, best % n

    def _nearest(self, X):
        """Closest points on the mesh and their triangles, exact (closestjit.Grid, as
        `brep._closest`): the triangle with the nearest centroid is not the closest on a CAD
        tessellation's slivers (0.25 mm off at p99 on the Flipper One's 0.13 mm facets, up to
        4.7 mm), and its plane then reads a shape that is not there."""
        from numba import config
        from . import closestjit
        if config.DISABLE_JIT or not closestjit.available():
            return self._nearest_numpy(X)
        if self._grid is None:
            tri = self.V[self.F]
            self._grid = closestjit.Grid(tri, self.resolution, adapt_cell=True)
        C, t, done = self._grid.closest(X)
        far = np.flatnonzero(~done)
        if len(far):
            C[far], t[far], _ = self._grid.closest(X[far], max_ring=int(self._grid.dims.max()) + 1)
        return C, t



def thresholds(cls="A", size=1.0, scale_g0=True):
    t = dict(CLASSES[cls])
    if scale_g0:
        t["G0"] = min(t["G0"], G0_PER_MM * size * (t["G0"] / CLASSES["A"]["G0"]))
    return t


def _edge_failures(live, th):
    """Apply the continuity limits to an explicit set of shared edges."""
    bad = {"G0": [r for r in live if r["G0"] > th["G0"]], "G1": [r for r in live if r["G1"] > th["G1"]],
           "kink": [r for r in live if r["G1"] <= th["G1"] and (r["stripeKink"] > th["kink"] or r["stripeJump"] > 1.0)]}
    if th["G3kink"] is not None:
        bad["G3kink"] = [r for r in live if r["G1"] <= th["G1"] and r["combKink"] > th["G3kink"]]
    return bad


def _face_wiggle(f):
    """Keep excess counts first. Rank bump-only failures by their own turn."""
    excess = f["extrema"] - f["extremaLimit"]
    bump = f["bump"]
    if f["wiggle"] and excess <= 0 and bump["deg"] >= KINK_DEG:
        return (0, bump["deg"]), {
            "face": f["face"], "point": bump["point"], "closed": bump["closed"],
            "value": bump["deg"], "limit": KINK_DEG, "unit": "deg"}
    return (1, excess, f["extrema"]), {
        "face": f["face"], "point": f["turn"] or f["point"], "closed": f["closed"],
        "value": f["extrema"], "limit": f["extremaLimit"], "unit": "extrema"}


def _reference_wiggle(f):
    """Rank visible ripples by turn, then count violations by excess.

    The largest half-wave can be on a different section from the most
    extrema. A curvature-rate maximum need not be on either section.
    """
    ripple = f["ripple"]
    if ripple["deg"] >= KINK_DEG:
        return (1, ripple["deg"]), {
            "face": f["face"], "point": ripple["point"], "closed": ripple["closed"],
            "value": ripple["deg"], "limit": KINK_DEG, "unit": "deg",
            "axis": ripple["axis"], "amplitudeUm": ripple["um"], "wavelengthMm": ripple["mm"]}
    limit = max(f["extremaLimit"], f["referenceExtrema"])
    return (0, f["extrema"] - limit, f["extrema"]), {
        "face": f["face"], "point": f["turn"] or f["point"], "closed": f["closed"],
        "value": f["extrema"], "limit": limit, "unit": "extrema"}


def check(shape, target="A", crease_deg=10.0, creases=None, samples=12, grid=None, scale_g0=True, detail=False,
          faces=True, limit=8, refine_grid=None, form=None, reference=None):
    """Grade a B-rep (STEP shape, face or surfacing.Surface) as class `target`
    ("A" or "A+"). Returns {"pass", "class" (the best class it meets: "A+",
    "A", or "none"), "target", "size", "worst": {metric: {"value", "limit",
    "edge", "faces", "point"}}, "failures": [the worst `limit` per metric],
    "counts", "creases", "thresholds", "seconds"}. See the module docstring
    for each limit and its source. `creases`: edge indices (as
    surfacequality.edge_continuity numbers them) that are meant to be sharp;
    edges turning more than `crease_deg` are creases too. If `refine_grid`
    exceeds `grid` and the first grade passes, return the grade on the
    finer face grid. Both grids use the same edge samples and part size.
    Without a `grid` each face is read at its own density
    (`_comb_stations`), at least `refine_grid`, in one pass. A face whose trim
    falls between them is read again at up to 20 * MIN_STATIONS.
    A face grade requires a measurable comb in both directions on the
    final grid. A missing direction raises ValueError. `form`: the surface
    the faces were made to follow (`MeshForm`), against which the wiggle
    count is judged (`face_metrics`); `reference`: the surface the faces
    are judged against extremum for extremum, plus visible ripple
    (`face_metrics`). Visible reference ripples come first in the wiggle
    failures, largest angle first, with amplitude in microns and wavelength
    in mm. The reported point is the crest on the inspected face."""
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_SHELL
    from OCP.TopoDS import TopoDS_Shape
    t0 = time.perf_counter()
    # Only an explicitly supplied inspection outlives this check.
    inspection = shape if isinstance(shape, _Inspection) else None
    # STEP may wrap separate panels or sewn shells in a compound.
    # Keep mixed and oversized assemblies on the per-face path.
    if faces and isinstance(shape, TopoDS_Shape):
        kind = shape.ShapeType()
        if kind == TopAbs_SHELL or (kind == TopAbs_COMPOUND and _share_compound_panels(shape)):
            shape = _Inspection(shape)
    if isinstance(shape, _Inspection):
        # Keep the raw topology for oriented pcurves. Each grade still
        # measures its own edge samples, span probes and face grids.
        rows, info = _edge_metrics(shape.topology, samples, shape.size, shape.evaluators,
                                   inspection=inspection)
        info["faces"] = shape.panels
        shape = shape.shape
    elif faces and (panel := _single_panel(shape)) is not None:
        rows, info = edge_metrics(panel.face, samples, part_size(panel), seams=True)
        info["faces"] = [panel]
    else:
        rows, info = edge_metrics(shape, samples, seams=True)
    size = info["size"]
    explicit = set(creases or [])
    cr = [r for r in rows if r["edge"] in explicit or r["G1"] > crease_deg]
    cr_ids = {r["edge"] for r in cr}
    live = [r for r in rows if r["edge"] not in cr_ids]
    fm = []
    if faces and grid is None:
        fm = _comb_metrics(shape, None, info["faces"], size, form=form, reference=reference,
                           floor=max(refine_grid or 0, MIN_STATIONS))
        # A long face trimmed short can fall between its stations: read that face finer.
        read = {m["face"]: m for m in fm}
        for floor in (5 * MIN_STATIONS, 20 * MIN_STATIONS):
            for fi, face in enumerate(info["faces"]):
                if not all(read.get(fi, {}).get("combSections", {}).get(d) for d in ("u", "v")):
                    for m in _comb_metrics(shape, None, [face], size, form=form, reference=reference, floor=floor):
                        read[fi] = {**m, "face": fi}
        fm = [read[fi] for fi in sorted(read)]
    elif faces:
        fm = face_metrics(shape, grid, size, info, form, reference)
    wig = [f for f in fm if f["wiggle"]]

    def passes(cls):
        th = thresholds(cls, size, scale_g0)
        bad = _edge_failures(live, th)
        bad["wiggle"] = wig
        return th, bad

    if faces and grid is not None and refine_grid is not None and refine_grid > grid and not any(passes(target)[1].values()):
        grid = refine_grid
        fm = face_metrics(shape, grid, size, info, form, reference)
        wig = [f for f in fm if f["wiggle"]]

    if faces:
        # A diagonal sliver may contain many isolated grid hits but no
        # stretch long enough to count even one turn. Allow refine_grid
        # to resolve these before checking coverage.
        measured = {m["face"]: m["combSections"] for m in fm}
        for fi in range(len(info["faces"])):
            missing = [d for d in ("u", "v") if not measured.get(fi, {}).get(d)]
            if missing:
                raise ValueError(f"No measurable {'/'.join(missing)} comb on face {fi} at grid {grid or 'auto'}. "
                                 "Try a finer grid or check for a collapsed surface.")

    best = "none"
    for cls in _ORDER[::-1]:
        if not any(passes(cls)[1].values()):
            best = cls
    th, bad = passes(target)
    keys = {"G0": ("G0", "mm"), "G1": ("G1", "deg"), "kink": ("stripeKink", "deg"), "G3kink": ("combKink", "deg")}

    def reading(row, metric):
        key, unit = keys[metric]
        lim = th[metric]
        result = {"edge": row["edge"], "faces": row["faces"]}
        if metric == "kink":
            # Report the same effect that ranked this edge, at its own
            # peak. A stripe can end even when its angle stays at zero.
            result.update(stripeJump=row["stripeJump"], stripeKink=row["stripeKink"])
            if row["stripeJump"] > row["stripeKink"] / lim:
                key, unit, lim, point = "stripeJump", "stripes", 1.0, "pointJump"
            else:
                point = "pointKink"
        else:
            point = {"G0": "pointGap", "G1": "point", "G3kink": "pointComb"}[metric]
        return dict(result, value=row[key], limit=lim, unit=unit, point=row[point])

    worst, failures = {}, []
    for m, (key, _) in keys.items():
        if not live:
            continue

        def severity(row):
            if m == "kink":
                return max(row[key] / th[m], row["stripeJump"])
            return row[key]

        worst[m] = reading(max(live, key=severity), m)
        for x in sorted(bad.get(m, []), key=severity, reverse=True)[:limit]:
            failures.append(dict(reading(x, m), metric=m))
    if fm:
        grade = _reference_wiggle if reference is not None else _face_wiggle
        ranked = sorted(map(grade, wig or fm), key=lambda item: item[0], reverse=True)
        worst["wiggle"] = ranked[0][1]
        if wig:
            failures.extend(dict(reading, metric="wiggle") for _, reading in ranked[:limit])
    worst["G2rel"] = ({"value": max(r["G2rel"] for r in live), "unit": "share"} if live else {})
    worst["G3"] = ({"value": max(r["G3"] for r in live), "unit": "1/mm^2"} if live else {})
    ok = not any(bad.values())
    out = {"pass": bool(ok), "class": best, "target": target, "size": size, "worst": worst, "failures": failures,
           "counts": {"singularFaces": sum(f["singular"] for f in fm), "edges": len(rows), "graded": len(live), "creases": len(cr), "openEdges": info["open"],
                      "faces": len(info["faces"]),
                      "fail": {m: len(v) for m, v in bad.items()}, "wiggleFaces": len(wig)},
           "creases": sorted(cr_ids), "thresholds": {**th, "creaseDeg": crease_deg, "sources": SOURCES},
           "seconds": round(time.perf_counter() - t0, 3)}
    if detail:
        out["edges"] = [{k: v for k, v in r.items() if k != "points"} for r in rows]
        out["faceMetrics"] = fm
    return out


def check_file(path, sheet=None, panel_gaps=None, **kw):
    """`check` of a STEP file (loadpath.step.read_step); `sheet`: a PNG path
    for a zebra close-up of each failing place (worst first). Optional
    panel_gaps=(reach_mm, pitch_mm) measures separate open rims.
    `faceWiggle` gives the faces that fail on their comb a size: which hold
    a wave that repeats, how deep, and where (`facewiggle`). It changes no grade.
    `flatFaces` says of each area that reads as flat whether it is one plane
    (`flatfaces`); a patchwork fails the grade, metric "flat"."""
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    from .step import read_step
    shape = read_step(path)
    detail = kw.pop("detail", False)
    rep = check(shape, detail=True, **kw)
    wavy = [f["face"] for f in rep["faceMetrics"] if f["wiggle"]]
    if not detail:
        del rep["edges"], rep["faceMetrics"]
    if kw.get("form") is None and kw.get("reference") is None:
        from .facewiggle import read
        rep["faceWiggle"] = read(_topology(shape)[0], rep["size"], wavy)
    if panel_gaps is not None:
        from .panelgaps import measure
        if len(panel_gaps) != 2:
            raise ValueError("panel_gaps requires reach and pitch in mm")
        rep["panelGaps"] = measure(shape, *panel_gaps, parallel_deg=rep["thresholds"]["creaseDeg"],
                                   detail=detail)
    if sheet:
        rep["sheet"] = failure_sheet(shape, rep, sheet)
    if kw.get("faces", True):
        # an area meant as one plane that came out in pieces off each other
        from .flatfaces import flat_shape
        flats = flat_shape(shape)
        rep["flatFaces"] = {k: v for k, v in flats.items() if k != "flats" or detail}
        if not flats["ok"]:
            w = flats["worst"]
            rep["pass"], rep["class"] = False, "none"
            rep["failures"] = [*rep["failures"], {"metric": "flat", "value": w["step"], "limit": flats["limit"], "unit": "mm",
                                                  "point": w["stepAt"], "pieces": w["pieces"], "flatness": w["flatness"], "area": w["area"]}]
    return rep


def failure_sheet(shape, rep, path, limit=12, stripes=16):
    """One zebra close-up per failing edge or face, in report order.
    Centre on the reported peak or comb turn. Return None for no views."""
    from . import surfacequality as Q
    from .surfacing import mesh as _mesh
    if not rep["failures"] or limit <= 0:
        return None
    faces, edges, _ = _topology(shape, seams=True)
    by = {idx: edge for idx, edge, *_ in edges}
    m = _mesh(shape, 0.01, 0.05)
    seen, items, titles = set(), [], []
    for f in rep["failures"]:
        if f["metric"] == "wiggle":
            feature = faces[f["face"]]
            where = f"face {f['face']} ({'closed' if f['closed'] else 'open'} section)"
        else:
            if f["edge"] in seen:
                continue
            seen.add(f["edge"])
            feature = by[f["edge"]]
            where = f"edge {f['edge']} (faces {f['faces'][0]}-{f['faces'][1]})"
        # A stripe may disappear without bending. In that case check()
        # locates the jump and the angular kink can be below its limit.
        if f["unit"] == "stripes":
            why = f"stripe jump {f['stripeJump']:.3g} > 1 pitch"
        elif "amplitudeUm" in f:
            where += f"  ·  {f['axis'].upper()} ripple {f['value']:.3g}° (limit {f['limit']:.3g}°)"
            why = f"{f['amplitudeUm']:.3g} µm amplitude, {f['wavelengthMm']:.3g} mm wavelength"
        else:
            why = f"{f['metric']} {f['value']:.3g} {f['unit']} > {f['limit']:.3g}"
        items.append({"centre": f["point"], "radius": max(part_size(feature) / 2, 0.01 * rep["size"])})
        titles.append(f"{where}\n{why}")
        if len(items) >= limit:
            break
    # A mean normal can cancel around a closed edge. Use the local
    # tessellation for camera orientation only, never to grade the join.
    _, _, triangles = m.nearest.on_surface([j["centre"] for j in items])
    for item, normal in zip(items, m.face_normals[triangles]):
        item["normal"] = normal.tolist()
    Q._closeups(m, items, titles, path, stripes, 520)
    return path


def summary(rep):
    """A check's headline for a report JSON: what failed and where."""
    return {k: rep[k] for k in ("pass", "class", "target", "size", "worst", "failures", "counts", "creases", "seconds")}
