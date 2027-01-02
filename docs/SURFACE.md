# Organic surfacing: any mesh in, editable smooth STEP out

A topology-optimized body, a scan or an AI-generated mesh (Tripo, Meshy) is
hundreds of thousands of triangles and no surface a CAD user can pick,
fillet, offset or shell. Topology-optimization codes stop at that mesh;
`loadpath surface` turns it into what a surfacing artist would have drawn:

    pip install "loadpath[surface]"
    loadpath surface generated.glb --size 72 --out pebble.step
    # pebble.step       one closed solid of B-spline patches
    # pebble.cage.obj   the Catmull-Clark control cage (the editable design)
    # pebble.json       tolerance and why, deviation both ways, smoothness

    # a loadpath part: the body smooth, bores and mounts still exact cylinders
    export_step(part, "part.step", surface="subd")

## How

1. **Intake.** Open, self-intersecting, double-walled meshes are wrapped by
   `exterior.load_exterior` (generalized winding number) onto the source's
   own triangles.
2. **Quad cage.** Instant Meshes (Jakob et al. 2015, BSD, `pyinstantmeshes`)
   lays an all-quad mesh whose edges follow the principal curvature
   directions. Its occasional leftovers (a small hole, a pinched vertex, a
   doublet) are repaired: holes are traced face by face round each corner,
   so one that passes a vertex twice is followed right, and an odd-sided
   hole (no quad tiling has an odd boundary) is closed after splitting every
   quad in four. Slivers in the input (exact bores and mount faces cut by
   manifold booleans are long triangles beside 0.07 mm ones) leave Instant
   Meshes nothing to extract at any density; the cage is then laid over an
   even resampling of the same shape and fitted to the original. The first
   density comes from the part: faces no wider than 1.2 x its thin walls and
   members (10th percentile of the distance straight through it).
3. **Fit.** The cage's control points move until its Catmull-Clark limit
   surface lies on the mesh: least squares between exact limit points and
   their closest points on the mesh, both ways, with correspondences across
   a thin wall rejected by their normals and the cage stiffened wherever the
   surface would fold.
4. **Tolerance from physics.** The cage is laid again finer until the
   two-way deviation (99th percentile) is within the tolerance, then faired:
   the bending weight rises until that budget is spent, so noise goes and
   design stays. The tolerance is a third of the process accuracy (FDM
   +-0.3 mm gives 0.1 mm: it adds 5% to the printed error, sqrt(1 + 1/9)),
   or twice the input's own measured noise when that is larger (fitting
   closer would fit the noise).

   **The worst point, not only the 99th percentile.** Every place where the
   surface misses the mesh by more than the process accuracy (three times
   the tolerance) is found and sorted. A place where the surface spans air
   (a ray along its normal goes on through air both ways) is a through-hole
   the cage closed: Instant Meshes drops handles smaller than its faces,
   and which ones it drops changes from run to run. Its diameter is twice
   the surface's miss there (the membrane sits a radius from the wall). A
   hole the process could print open (FDM: 2 mm and up) makes the cage
   finer, to an edge under 0.7 of the diameter (four edges round it); a
   smaller one is reported in `worst.holesClosed`, since the printer would
   not leave it open either. Every other miss is a surface miss. One over
   twice the accuracy is a feature narrower than the faces, and the cage
   gets finer for it too; the rest pull harder (minimax reweighting, each
   point's weight times (miss / 0.75 aim)^6 a round, at most x17) until every place is within the accuracy
   less the patches' own third of the tolerance, so the fit spends its
   freedom only where the shape is tight, and the 99th percentile still
   holds. `worst.patchesMax` bounds the written faces (limit miss plus
   patch-to-limit). Euler numbers of mesh and cage are reported side by
   side, so a lost handle is never silent.

   **Put right in place, not laid again.** Instant Meshes lays one edge
   length everywhere and lays the whole cage afresh each time it is asked,
   so a finer cage for one tight place moves every other place too (a hole
   kept open on one lay closed on the next, on the arm link). Once the
   part as a whole is within the tolerance the cage that is already fitted
   is edited where it is wrong (`subdedit.py`), and every other face keeps
   its corners and its control points:

   - *A bridged hole is cut in.* The surface over each mouth of the hole is
     a membrane in air; two membranes that face opposite ways with a
     straight way through air between them are the two mouths of one hole.
     The face over each mouth is removed and the two openings are joined
     by a tube of quads down the hole (four faces on a thin web). A handle
     costs eight valence-5 vertices on any quad mesh (sum(4 - valence) =
     4 x Euler number), here the corners of the two removed faces.
   - *Two holes run together get their bridge back.* The remesher
     sometimes joins two holes through the material between them; the
     slit's two walls then sit inside the solid facing each other, where
     no closest point pulls them out (the mesh round them faces the other
     way). Limit points inside the mesh whose normal leads through solid
     to the facing wall mark it; the wall faces are removed and joined by
     a tube whose inside is material.
   - *Faces too wide for the shape* (a miss over twice the accuracy) are
     first fitted again on their own: on a 5-7k cage the whole-cage fit
     stops with a few places unconverged, and most such misses go with
     nothing but that. What is left is inset: a ring of quads inside the
     flagged faces' outline, eight star points per place (any local
     refinement of a quad mesh ends its new lines in 3-5 pairs; a ring is
     the cheapest).
   - *Only the control points round an edit are fitted again* (four rings
     of faces), the same two-way least squares on the limit points they
     move, the rest held. The worst-point pull uses the same local fit,
     and where a pull stops gaining (the worst miss falls by under a
     tenth) the faces that still miss are inset and fitted, so a place
     over the accuracy gets finer faces rather than a finer cage.

   An edit that folds the surface, leaves the cage open or makes the
   worst point worse is not made. Only if edits leave a printable hole
   closed or a miss over three times the accuracy does the old route run (the cage laid once more
   with space blown up round the flagged places, `quad_cage(..., finer=)`,
   then finer everywhere). A cage whose 99th percentile is within 15% of
   the tolerance is fitted on from where it stands before any new cage is
   laid. `tries[].edits` in the report lists what was done. If the
   rectangles along the lines do not sew into a closed solid, or the
   written file does not read back as one, the faces are written one by
   one.
5. **Patches along the cage's own lines.** Every edge line leaving a star
   point (a vertex with 3 or 5+ edges) is drawn on until it meets another
   star point or a line already drawn (a motorcycle graph). Between the
   lines lie rectangles of cage faces with star points only at their
   corners, and each rectangle is one bicubic B-spline face. Every line is
   fitted once as a cubic spline (exact where the limit surface is
   bicubic; toward a star point its knots halve down to the samples'
   spacing, 1/32 of an edge, and it is fitted to the exact limit points
   and tangent planes),
   and both rectangles beside it take that same curve as their edge, so
   neighbours share edges exactly. Inside, the poles are fitted to the
   exact limit points and tangent planes (Halstead masks at the star
   points). A rectangle that wraps round a member (the lines closed a
   band round it, so two opposite sides meet) is cut across the middle:
   as one face its 2-D curves are ambiguous at the seam and a reader that
   rebuilds them by projection gets the face back invalid. Face count goes
   with the star points, not the cage: a few
   hundred faces where face-by-face patches gave thousands. Where the
   layout does not come out (a line that closes on itself, a fit outside a
   third of the tolerance, neighbours meeting at more than 1 degree) the
   faces are written one by one as before: regular ones exact bicubics
   packed into rectangles, star point ones degree-7 patches.
6. **Solid.** Sewn, checked, written; for a part with exact features the
   smooth body is cut by the exact cylinders, boxes and spheres in
   OpenCascade.

## Numbers (2026-11-21)

| input | cage | STEP faces | time | deviation p99 / max | worst kink | valid, volume |
|---|---|---|---|---|---|---|
| Tripo-style pebble (holes, double wall, jitter) | 5642 quads | 241 (was 525) | 2.2 min (was 12.5) | 0.071 / 0.27 mm, every place within 0.3 (was 0.095 / 0.35) | 0.005 deg (was 0.63) | yes, -0.004% (was -0.14%) |
| optimized arm link body (quick run, 2026-11-21) | 6.5-7.0k quads (was 8383) | 653-750 (was 4173) | 2.6-3.7 min (was 20.5) | 0.09 / 0.27 mm away from 1 mm pinholes (was 0.093 / 0.65) | 0.03 deg | yes, -0.01% (the old route left 4 free edges: not a solid) |

Tolerance 0.1 mm (a third of FDM's +-0.3 mm) on both, on the 99th
percentile; the worst point is held to the accuracy itself. On the arm
link the first version of this table (6389 quads, 598 faces, 3.2 min) held
only the 99th percentile: the worst point was 1.37 mm on one run and 0.58
on the next, where the cage had closed a 2.7 mm through-hole at a member
join on one and not the other. Bounding it by laying finer cages until
every printable hole came out open took a 12-13k cage, 887-957 faces and
8-10 min (6.4 min on the machine these rows were run on). Now the first
cage within the tolerance is put right in place: over nine runs the edits
were a hole cut in (4 faces), a bridge laid across a slit (4 faces), a
few faces fitted again, and one to three places inset at the worst-point
stage, 5-31 s a cage; every run a valid closed solid with every place
within 0.3 mm. What is left closed is the ~1 mm pinholes FDM cannot print
open (`worst.holesClosed`, mesh Euler number -32, cage -22 to -26). The
first cage's edge is now the member thickness (it was 1.2 times it, and
on every run the first cage missed the tolerance and a second was laid).
Same machine (4 cores), same input, run one at a time. Earlier
(2026-11-17): soft plate + exact bore 146 B-spline faces + 1 cylinder,
250 s.

**Fewer star points (`subdcoarse.py`).** Every STEP face is a rectangle
between lines drawn from star points, so the face count goes with them.
Instant Meshes leaves many in pairs (a 3 diagonal to a 5, two 3s across a
quad) where its field turns and the shape does not ask for it. Once the
cage is within the tolerance and put right in place, edge rotations and
diagonal collapses (Tarini et al. 2010) take such pairs away, a move kept
when the lines its vertices send out (a star point sends one per edge)
fall; a rotation that changes nothing on its own is taken when the move it
makes possible next to it gains. The moved neighbourhoods are fitted again
and the moves stand only if the 99th percentile holds and no new place
misses by twice the bound (else the vertices round the new miss are left
alone and the rest tried again). Polychord collapse, the usual global
move, does not apply: on the arm link's cage three rings of quads out of
thousands do not cross themselves. Arm link: 279 -> 214 star points, 774
-> 611 STEP faces; pebble 93 -> 86, 241 -> 230.

Where the time went: the fit's closest points (now a compiled kernel,
`closestjit.py`), the least squares (the sample rows are gathered onto the
limit points they pull, so the normal equations are M^T diag M and the
matrix with one row per sample is never formed; conjugate gradients from
the last answer, preconditioned by one factorization a round; a round stops
once no control point moves more than a fiftieth of the tolerance) and the
density search (the next cage's size from the error rate the last two
tries show, aiming just under the tolerance: the old step overshot to a
cage half again as fine as needed, with more star points).

Fewer faces again (2026-11-24): rectangles side by side that together
make one rectangle are merged into one B-spline (the motorcycle graph runs
every line on until it meets another, so a line often parts two
rectangles of the same width; a B-rep face may meet several neighbours
along one side); the star points the worst-point insets cut in (eight a
rectangle) are cancelled in a second pass held to the pulls' aim; and the
density search steps without a 4x cap, with a rate floor of 3 (near the
tolerance the bench parts converge at 2.6-4.5; a floor of 2.5 laid the
pebble's cage 40% finer than needed). Pebble: 4 lays -> 3, 5642 -> 4223
cage faces, 86 -> 71 star points, 230 -> 174 STEP faces, 172 -> 147 s.
Arm link: no change beyond run-to-run scatter (back to back, same machine:
605 -> 610 STEP faces, 325 -> 358 s; five runs span 547-646): its cage
meets the tolerance on the first lay, merges take 18-37 faces off, and
Instant Meshes' scatter in star points is larger. Its remaining star points
are mostly 3-5 pairs one or two edges apart (dislocations): they cancel only
by gliding to a partner (below).

Pairs slid together (2026-11-24, `subdcoarse.glide`): most star points
left after cancelling are a 3 and a 5 on one quad, a dislocation of the
grid that no single move removes. An edge rotation that takes an edge
from the 5 and gives one to the 3 moves the pair whole one edge on (Peng
et al. 2011); a breadth-first search over such rotations (at most 24, each
place once) finds the shortest walk to where a move takes star points
away, and only that walk is made. The fit check is the same as for
cancelling. Arm link: 245 -> 156 star points, 466 STEP faces (605-646
before), valid, every place within the bound, 311 s; pebble 52 star
points, 132 STEP faces (174).

After the worst-point insets (2026-11-24): an inset's finer faces are
bounded by four 3-5 pairs at its corners, so they cannot all go; the
second pass slides and cancels the rest held to the aim, and where a place
would miss again the star points round it stay (up to four tries). A ring
of quads split instead adds no star points but runs 1,400-10,800 faces
round the arm link's cage. Arm link now 406-447 STEP faces (605-646 at the
start of the day), 300-320 s, valid, within the bound; pebble 132.

![Arm link STEP faces before and after](images/surface/arm-link-step-faces.png)
![Pebble STEP faces before and after](images/surface/pebble-step-faces.png)

**Face by face (the fallback).** Rectangles of regular cage faces are grown
greedily and each becomes one clamped bicubic B-spline; faces at a star
point stay whole as degree-7 patches, split once toward it where that
misses the limit by more than a third of the tolerance. The file's points
are written unrounded: rounding a degree-7 patch's poles to 10 nm moved it
off its own edges and readers could not mesh it.

## Parts it had not seen (2026-11-24)

Run cold on the 35 g wrist link (genus 34; a surface test only: on 2027-01-02 the
tetrahedral check found that part too soft for its goal) and two held-out benchmark
parts (`loadpath/evals/heldout`), one at a time beside other work:

| part | cage faces | STEP faces | p99 mm | worst mm | time | |
|---|---|---|---|---|---|---|
| wrist link, 35 g | 11941 | 1228 (was 1635) | 0.094 | 0.64 (0.46 before a pull that is now undone), one 2.6 mm hole closed | 46 min | valid |
| spool arm | 6576 | 628 | 0.088 | 0.26 | 10.5 min | valid, within the bound |
| box cover | 11875 | 694 | 0.123 | 0.68 | 14.5 min | valid, over tolerance at the face cap |

What broke, and what was fixed at the cause:

- Every edit and every star-point move on the wrist link was refused: the
  fit had left four folds, and `repair` refused any edit whose surface had
  any fold. It now refuses only folds the cage did not have
  (`subdedit._new_folds`). A place that already missed counted as new when
  its middle shifted by half a millimetre; places are now matched within a
  face.
- The density search kept its last try. A lay with finer spots at the
  12000-face cap closed five holes where the plain cage closed one, and
  then laid the same cage three times; the best try is kept, and the cap
  stops the search after its one spot lay.
- The box cover had no cage at any density: its flat faces are 48 mm
  triangles, and Instant Meshes lays its field over the input's vertex
  graph. A mesh with an edge longer than the quads is laid out on an even
  resampling, whose signed distance is now signed by pseudonormal (1720 s
  to 122 s).
- Instant Meshes can leave two quads closed on each other (a shell of no
  volume); they are dropped instead of failing the cage.
- A worst-point pull that makes the worst place worse is undone.

Left open: a sharp-edged part (the box cover) does not reach 0.1 mm at
12000 faces (error falls as h^1.5 at its creases; the edges come out
rounded and wavy, see the close-up), so prismatic parts want creases;
the wrist link's 2.6 mm hole through a 1.1 mm web cannot be cut into faces
wider than the web (its tube folds), which wants local refinement before
the cut; the worst-point pull on the wrist link moves control points 2-3
mm near that bridged hole and is undone.

![Wrist link before and after](images/surface/unseen-wrist-link.png)
![Spool arm](images/surface/unseen-spool-arm.png)
![Box cover](images/surface/unseen-box-cover.png)

## Sharp creases (2026-11-24)

A box's edges are not rounded: the feature lines of the mesh become
infinitely sharp crease edges of the cage, and the limit surface turns the
corner there exactly (`loadpath/subdcrease.py`, on by default,
`surface_mesh(creases=False)` to switch off).

![40 x 30 x 6 mm box: rounded before, creased after](images/surface/box-creases.png)

- **Which edges.** A smooth surface rounds a corner of turn theta over
  about one face h and misses it by the sagitta, h theta / 8; so an edge
  is a feature once theta > 8 tol / h. The turn must also hold half a face
  away on both flanks (a marching-cubes ripple turns sharply between two
  triangles and is level again a millimetre on), the line must not zigzag
  more than the tolerance about itself averaged over a face (a field's rim
  cut on the voxel grid), a network with a corner every face or so is a
  staircase, not lines, and an open line must end at a corner (a fragment
  of a rim whose rest is ragged). The arm link body has sharp rims round
  its holes, all ragged: it gets no creases and fits as before. The box
  cover gets 31 clean lines, its outline and the four bolt holes' rims.
- **Laying them.** Instant Meshes' field is turned along the creases
  (extrinsic, so the rows lie on both sides of a narrow face), each line
  is traced through the cage's edges (shortest path, weighted by distance
  from the line) and its vertices moved onto it.
- **The rules.** A crease edge's new point is its midpoint, a crease
  vertex goes (1/8, 6/8, 1/8) along its two crease edges, a corner of
  three stays put; the limit is (a + 4v + b) / 6 on a crease. Fairing,
  star-point moves and edits all carry the creases; the patch layout cuts
  its rectangles along them and fits each side with its own normals.
- **Box (40 x 30 x 6 mm, tol 0.1):** 18 faces, p99 0.094 mm, max 0.3 mm
  smooth -> 6 faces, p99 0.012 mm, max 0.019 mm creased.
- **CAD parts (2026-11-24).** A CAD export's long thin triangles tear
  Instant Meshes' crease-aligned extraction, so the mesh is first remeshed
  to even triangles a quarter of the face size with the feature lines kept
  as edges (Botsch-Kobbelt, gpytoolbox `remesh_botsch`, after splitting
  every edge down to that size). The face size is at most 2/3 of the
  narrowest flat between two creases (a 2 mm pocket wall needs rows on
  both of its edges and one between). Each line is traced as a path of
  cage edges that turns only near its ends, then anywhere at a cost of two
  faces a turn; a closed rim as a ring round the hole. A move that would
  fold a face drags its neighbours along and is refused if it still folds.
  Lines that meet are laid as a network, whole or not at all (a crease
  that stops tears the layout round it); up to three densities are tried
  and the best whole networks kept, smooth only when none lands.
- **What keeps them true.** A crease's limit points are pulled onto the
  part's edge itself, not just onto one face's plane. The bending term has
  no crease rows, outside or inside (a smooth point's bending reads its
  crease neighbour's Laplacian, and bending a closed crease toward straight
  shrinks it like a pulled string: a 4 mm hole's rim drew in 0.6-1.7 mm);
  the fairing also stops before it closes a hole the process prints. In
  the rectangles, a line stops where it crosses a crease, and the knots
  toward a star point on a crease are halved as often as elsewhere
  (fewer left rectangles folded beside star points on a many-hole lid's
  creases; see below).
- **Own test parts (tol 0.1, not the held-out set):**

  | | smooth STEP faces | p99 / max mm | creased STEP faces | p99 / max mm |
  |---|---|---|---|---|
  | box 40 x 30 x 6 | 18 | 0.094 / 0.30 | 6 | 0.012 / 0.038 |
  | plate 60 x 40 x 8, 4 holes, pocket | 176 | 0.091 / 0.26 | 116 | 0.056 / 0.24 |
  | L-bracket 50 x 30 x 40, 2 holes | 112 | 0.081 / 0.26 | 82 | 0.055 / 0.20 |

  All valid solids. Organic parts (arm link, pebble) find no feature
  lines and fit as before.

![plate: input, smooth STEP, creased STEP](images/surface/plate-creases.png)

![L-bracket: input, smooth STEP, creased STEP](images/surface/lbracket-creases.png)

## Many-hole optimized parts (2026-11-25)

A topology-optimized part with many holes (a box cover, 23 holes; a
fastened lid, genus 15; a wrist link, genus 34) ran out of 15 GB at 0.1 mm
or came out as thousands of face-by-face patches that did not sew. Root
causes, each fixed where it starts:

- **Memory.** The feature remesh split every long CAD triangle down to the
  remesh step before Botsch-Kobbelt, a quadtree that makes (L/step)^2
  triangles per sliver (12M on the lid). It now splits to four steps and
  lets the remesh do the rest (1.5 GB). The closest-point search split the
  mesh the same way and answered from 16 nearest centroids (up to 0.07 mm
  wrong); it now files each triangle in a uniform grid by points no more
  than half a cell from any point of it and searches rings of cells until
  no nearer triangle can exist: exact, 0.13 GB, 0.85 s per 760k points.
- **A crease right round a hole's rim** with no star point on it closed a
  line on itself; the ring is opened at a seam (the vertex most lines
  meet) with lines drawn out from it.
- **Folds at creases** were read where a quad was compared with normals
  averaged across the crease; each quad is now compared with its
  neighbours across smooth edges only. **A crevice narrower than the
  process prints** (a 0.1-0.5 mm wedge where a boss meets two walls) is a
  closed gap, not a miss to chase with finer faces.
- **The rectangles.** A line stops at a crease corner even where it runs
  straight on; the rectangle beside it had the stop mid-side, so a line is
  drawn out from every stop. A crease that turns at a regular vertex, three
  or more creases meeting, and a crease's free end (a dart) give a limit
  that is no bicubic (0.03-0.11 mm a face off): those vertices are stops
  and get star points' knots. If the rectangles still meet at more than
  KINK (1 deg) but face-by-face patches do not sew, the rectangles are kept.
- **Kinks beside star points (open patches).** H samples every 1/16 of a
  cage edge, so knots halved to 1/16 left the last span with its two ends
  and nothing between: the fit folded there (1.5 deg between rectangles on
  the lid), and a fifth halving was singular. The faces round each
  irregular vertex are now subdivided once more on their own
  (`subdlines.finer_grids`: the face's fine faces and three rings, closed
  by a mirrored copy glued along a creased rim; equal to the whole cage's
  next level to 1e-14), the regular faces the halved knots run through
  get the bicubic through their own samples (exact there), and the knots
  halve to 1/32. Rectangles now meet at 0.07 deg (lid), 0.05 (wrist link),
  0.005 (plate), and fit the limit to 0.0025-0.004 mm (was 0.015).

| tol 0.1 | before | after |
|---|---|---|
| fastened lid (dev) | 12k face patches, 66 free edges, 10.5 GB | 779 faces, valid, p99 0.083 mm, worst kink 0.07 deg (was 1.5), 10.1 min, 7.6 GB |
| wrist link (dev) | 10,012 face patches, 18 free edges | 1,400 faces, valid, p99 0.075 mm, worst kink 0.05 deg, 11.6 min, 8.1 GB |
| box cover (held out, measured once) | out of memory; capped: 12,910 faces, 39 free edges, p99 0.17, 18/27 lines | 858 faces, valid, p99 0.070 mm, max 1.14 mm, 26/27 lines, 16.5 min, 8.4 GB |

**Holes the printer closes.** Instant Meshes drops a handle narrower than
its faces and the fit spans it. Whether that is right is the process's
call: a hole under the smallest the process prints open (FDM 2 mm) closes
on the printer anyway, so the printed part has it filled, and filling only
adds material, which never makes a linear-elastic part more compliant (the
check still holds); opening it to the minimum would take material out of
the members round it that the check never saw. So such holes are filled,
and the report says so: `worst.topology` gives the genus in and out, each
hole filled with its diameter and the reason, and handles lost where no
place misses (a membrane within the bound all round: narrower than twice
it). A printable hole closed, a handle the cage made up, or a loss it
cannot account for fails the run's `within`. Fastened lid: genus 15 in,
12 out, a 0.71 mm hole and two under 0.54 mm filled. The box cover's cage
filled four (genus 23 in, 19 out).

![box cover: input, STEP, bolt seat and web openings](images/surface/box-cover-many-holes.png)

## Curvature continuity at star points (2026-12-12)

A Catmull-Clark limit surface has a tangent plane and no curvature at a
star point, so patches fitted to it there met G1 to a fraction of a degree
and never G2. Each star point now gets a cap that is G2 by construction
(`loadpath/subdg2.py`, on by default, `surface_mesh(g2=False)` for the old
fitted corner): over the star point's tangent plane the surface is a
height graph; inside a cell 1/16 of a cage edge it is the least-squares
quadric through the limit points, and over the two rings of knots round
the cell the difference from the limit is taken to zero by quintic Hermite
interpolation of its 2-jet. A quadric of a bicubic is bi-6, so each cage
face at a star point is one bi-6 B-spline face, and the rectangles are
trimmed along their own parameter lines and fitted only outside the cell,
where they are the limit surface itself and C2 to each other (the method
follows Prautzsch 1997 / Reif 1998 freeform-spline caps and the Levin 2006
/ Zorin 2006 blend of a subdivision surface with a polynomial).

Same saved cages before and after, every shared edge measured by
`surfacequality.edge_continuity` (p99 / max):

| | STEP faces | G1 deg | curvature jump /mm | deviation p99 / max mm | patches from the cage |
|---|---|---|---|---|---|
| pebble (74 star points), before | 196 | 0.22 / 0.40 | 0.16 / 0.77 | 0.082 / 0.195 | 29 s |
| pebble, capped | 508 | 0 / 0 | 0 / 0 | 0.083 / 0.195 | 19 s |
| arm link (346), before | 843 | 0.40 / 1.73 | 0.44 / 3.5 | 0.075 / 0.49 | 146 s |
| arm link, capped | 2331 | 0 / 0 | 0 / 1e-5 | 0.075 / 0.45 | 109 s |
| arm link, second cage (364), before | 917 | 0.28 / 1.62 | 0.29 / 16.5 | 0.084 / 0.41 | 153 s |
| arm link, second cage, capped | 2485 | 0 / 0 | 0 / 0 | 0.084 / 0.38 | 109 s |

(zeros are below 5e-6.) All six are valid solids that read back valid.
The caps leave the limit surface by at most 0.014 mm (pebble) and 0.028 mm
(arm link), counted against the patches' third of the tolerance. The
Class-A gate (`loadpath surface-check`, docs/CLASS-A.md) now passes every
edge of all three on position, tangent and stripe kink.

![Zebra and mean curvature at a star point, before and after](images/surface/g2-star-point.png)

Not yet: about 2.6 times the STEP faces (one per cage face round each star
point); inside the two blend rings the cap adds curvature of its own over
a tenth of a millimetre (p99 0.6 /mm on the pebble, 3-4 /mm on the arm
link's tightest corners), continuous but not what a designer would draw;
the gate still fails 44 of 508 pebble faces and 374 of 2331 arm link faces
on ripple inside a face, which is the fit following the input mesh's own
lumps, not the joins; star points on a crease keep the fitted corner.
Checked against a quadric's own graph and cube, icosahedron and
hexagonal-prism cages (tests/test_subdg2.py). Files: project files
`surface/class-a/g2/`. The quality gate is in [CLASS-A.md](CLASS-A.md) and
the edit tools that re-check (match, fair, move) in
[SURFACE-EDIT.md](SURFACE-EDIT.md).

Caps written into their rectangles (2026-12-31, `subdg2.join`): a cap is C2
to its rectangle in the rectangle's own parameters, so the two together
are one untrimmed bi-6 B-spline, the same surface to round-off. Each join
saves a face and costs poles (four a knot span and direction for one), so
the cheapest go first until the file has grown by about 25 MB
(`subdg2.POLES`); `lay_out(whole=False)` writes them apart as before. The
new `skins` case of `python -m loadpath.evals.surfaces.run` measures parts
that loadpath made itself (no drawn original), before and after this and the
exterior fixes in [SHROUD.md](SHROUD.md):

| | STEP faces | edges over the G1 limit | edges that kink a stripe | faces with waves |
|---|---|---|---|---|
| optimized bridge, before | 1109 | 0 | 0 | 189 |
| optimized bridge | 483 | 0 | 0 | 249 |
| drone canopy exterior, before | 1072 | 37 | 71 | 204 |
| drone canopy exterior | 143 | 0 | 0 | 102 |

Neither passes the Class-A gate: waves inside faces remain. The bridge's
surface is the same before and after; its faces are fewer and larger, and a
larger face shows more of the surface's curvature turns, so more of them
fail. Star points on a crease still keep a fitted corner, and on an arm link
the breaks left sit there (27 edges in one run, up to 9.9 degrees beside the
crisp mount faces).

Tried and dropped the same day: a bending weight for each control point, so
that a tight rim does not stop the flats round it from being faired. On the
same cages the faces with waves went 91 -> 78 of 143 on the canopy, but
70 -> 74 of 443 on an optimized cantilever and 314 -> 320 of about 960 on
the arm link.

A STEP that misses its tolerance says so (2026-12-31). `loadpath surface`
used to report `ok` for any valid closed solid. Now `ok` is false, `missed`
says what was missed and where, the command warns and exits 1, and
`export_step(surface="subd")` writes the part the usual way instead. The
35 g wrist link had been passing with 1.48 mm at the worst point and two
printable holes closed. Its cage was at the 12,000-face limit with 158
crease edges squeezing the faces beside them, so at the limit a creased cage
that misses is now laid again smooth, and holes still closed after the
worst-point pulls are cut in place:

| wrist link, tolerance 0.1 mm | p99 mm | max mm | places over 0.3 mm | printable holes closed |
|---|---|---|---|---|
| before | 0.137 | 1.48 | 10 | 2 |
| after | 0.077 | 0.42 | 0 | 0 |

(The 0.42 mm is at a hole under 2 mm that the printer closes too. The STEP has
3392 faces for 2625, valid and closed, 13 minutes on four cores; memory peaked
at 6 GB once each round freed the last one's meshes, over 14 GB before.)

Where a generated exterior's waves come from (same day, drone canopy).
Measured as the normal's RMS turn off a local quadratic within 6 mm, 90th
percentile: 6.2 degrees as fitted, 5.7 from `loadpath resurface` (62 faces,
0.17 mm off at the 99th percentile), 4.6 with the mesh faired by up to 0.3 mm,
which also rounds the posts' seats. The large swirls in the stripes stay in
all of them: they are the form the shape steps leave, so a fit or a filter
cannot take them out. Fairing the envelope's distance field instead swelled a
flat 9-cell slab by 0.2 cells (the filter reaches the other wall) and was
dropped. On the optimized bridge fairing the mesh first gave no gain (249 of
483 wavy faces before, 267 of 533 at 0.1 mm, 243 of 398 at 0.3 mm) and parted
a thin link; `meshfair.fair_mesh` now never thins a neck.

Waves of two cage edges (#222). `surface-check` sizes a wave that repeats inside a face
(`faceWiggle`, docs/CLASS-A.md). On what `loadpath surface` wrote, 149 of 252 flagged faces had half a wavelength under
1.2 cage edges, bunched at one edge (speaker 52 of 116, tool grip 47 of 63, canopy 29 of 43, bridge 21 of 30). The
bicubic's own ripple there (`subd.span_ripple`) is mostly under a tenth of what the face read: the control points
alternate, following the mesh's noise within the tolerance. One bending weight served the whole part, and
the tightest rim used the tolerance up first (on the canopy the first rung already missed, so it had no
bending at all). Each control point now has its own weight, raised while the faces round it have tolerance to
spare (`subd._place_bending`, up to six more closest-point iterations), never below the one weight the ladder left, and
kept only where the 99th percentile stays where the ladder left it. Whole `loadpath surface` runs before and after,
tolerance 0.1 mm:

| | flagged faces | waves under 1.2 cage edges, summed height um | p99 mm | CPU s |
|---|---|---|---|---|
| drone canopy, 143 faces | 43 -> 36 | 953 -> 831 | 0.095 -> 0.097 | 111 -> 120 |
| tool grip exterior (evals/products), 153 | 63 -> 41 | 491 -> 211 | 0.080 -> 0.081 | 239 -> 262 |
| speaker exterior, 219 | 116 -> 112 | 1544 -> 1306 | 0.097 -> 0.098 | 375 -> 401 |
| optimized bridge, 483 | 30 -> 22 | 270 -> 188 | 0.082 -> 0.083 | 196 -> 200 |
| plate with a pocket and four holes, creased, 136 | 8 -> 3 | 71 -> 9 | 0.047 -> 0.046 | 278 -> 282 |
| box, L-bracket, creased, ladder already at 131 | no round held: as before | | | 29 -> 30, 133 -> 135 |

Two single worst places read worse: on the plate one pair of patches at the end of a crease meets at 0.55 degrees (0.19
before; 99th percentile 0.0004 both), and on the bridge one star point's cap adds more curvature (5.4 /mm, 4.2 before).

![Zebra stripes of the speaker and the canopy, before and after](images/surface/bending-by-place.png)

Two things did not work. Weights that may fall where a face misses went to 4e-5 beside a 0.09 mm gap in the speaker's
port, which no face of that cage reaches, and rang there. Six iterations a round, each settled before the weights move
again, cost several times as much for about the same (speaker 1096 um, canopy 715, 22 flagged on the bridge). What this
does not touch: waves longer than about 1.4 cage edges, which are in the mesh (above), and those beside rims tighter
than the cage, which need a finer cage there. None of the four passes Class A.

First cage from curvature (same day): the first cage's edge is now the one
at which a cubic follows the mesh's bends to the tolerance over 99% of its
area, h = (384 x 0.9 tol / k^3)^(1/4) at the curvature k that 1% of the
area exceeds (`subd._curvature_edge`; organic parts only), no longer just
the members' thickness. The stand-in pebble (a superellipsoid with three
rounded holes, not the generated one of the tables above) went from two
lays (174, then 2792 faces) to one of 756: whole run 139 s -> 48 s, 39 star
points, 278 STEP faces (was 520), p99 0.082 mm, every place within the
bound, valid. The closest-point grid of a fine mesh is also built 5x
faster (`brep._reps`: four points a triangle).

A fitted corner beside capped ones (fixed, same day): on a fresh arm link
cage (8958 faces, 252 star points, a crumpled spot of 3- to 10-valent
points 0.3 mm apart left by an inset) the capped layout kinked 1.35 deg and
left 44 free edges. A star point no cap fits keeps a corner fitted to the
limit, and that fit's residual spread through the least-squares fit of the
rectangle into the rings round its other, capped corners (7e-5 mm), so the
caps of one star point, which take their sides' 2-jets from different
rectangles, met 0.008 mm apart. The rows round a capped corner's cell, out
to twice the cap, are now held hard (rectangles and lines). The whole arm
link run then caps 251 of 252 star points: 1672 STEP faces, valid, 0 free
edges, 6.9 min; the gate fails 3 of 4717 edges on tangent and 20 on stripe
kink (the crumpled spot, where one cap is 0.045 mm off the limit and adds
60 /mm) and 425 faces on ripple. A capped layout that still kinks or does
not sew is laid without caps (`capsDropped` in the report), not face by
face.

Real product meshes (2026-12-12, a 260 mm water bottle, 12,000-face cages):
a few star points whose limit surface folds over cannot be capped, and the
whole part then lost its caps (1410 of 2211 edges kinked) or its lines
(face by face: 413 tangent breaks). Two causes. A one-face line from a
fitted star point to a capped one also asked for the tangent plane at the
capped end, where its last knot span has one free coefficient, already
used by the limit point: the fitted half bent 1.19 degrees. No tangent row
at a capped end now. And where two rectangles still meet over the gate's
tangent limit beside a fitted corner, only the capped star points of those
two become fitted (`caps.keptFitted`) and the layout is laid once more.
A layout that misses the limit is kept unless face-by-face patches come
closer. The same cages: 0 and 1 tangent breaks, 29 and 80 kinked edges,
all at the folded neck, which is the cage's fault (a 20-valent fan closing
the neck).

The cap's blend and the bump beside a star point (same day): the 2-jet of
the difference is now carried to zero by the one degree-6 polynomial that
also has no third derivative at the cap's outer edge, so the cap adds no
break in the slope of the curvature comb there (median 0.7 -> 0.05 /mm^2
on a pebble's cap-to-rectangle edges; 0.1 between two rectangles). The
curvature a cap adds has a floor: the limit's own mean curvature swings
with direction round a star point at every scale (`caps.curvatureRipple`,
the same at cells of 1/8, 1/16 and 1/32 of an edge), a cell has one
curvature tensor, and the caps sit at about 1.5 times that swing. A
quadric chosen for least added curvature gains 1%, a wider blend lowers
the rate and not the amount, and a degree 3-6 guide halves the error on a
sphere but doubles it on fitted cages. The lever left is the surface the
cage defines at the star point (the subdivision rule or the cage's fit
there), not the cap.

## Curvature ripple away from star points (2026-12-12)

What still fails the Class-A check (`loadpath surface-check`, `wiggle`: an
iso-curve whose curvature turns three times, each by a degree of turning)
is not at the star points. On a holed pebble's 278 faces 47 fail; the
turn in the curvature is within half a cage edge of a star point on 10 of
them and more than 1.5 edges away on 24 (`turn` in each face's metrics
now names the place).

The cause is the bicubic itself. A uniform cubic B-spline with its control
points on a circle, each span turning theta, has a curvature that swings
by theta^2 / 8 of the circle's over the span, a turning of theta^3 / 16
(`subd.span_ripple`, to leading order). No control points remove it. It
reaches the check's 1 degree at theta = 0.64 rad (`subd.span_angle`). The
cage sized for distance alone (0.1 mm) has 3.6 mm edges on that pebble,
whose hole rims bend at 1.6 mm: 2 rad an edge.

`--ripple 1` (`surface_mesh(ripple=)`) sizes the cage by that angle and
by the distance rule place by place (`subdsize.py`): Instant Meshes lays
one edge length everywhere, so it lays it over a copy of the mesh in which
every edge is scaled by the size wanted there (as-similar-as-possible),
and the quads are carried back. Same pebble, same tolerance:

| | cage edge mm | cage faces | star points | STEP faces | faces failing | s |
|---|---|---|---|---|---|---|
| default | 3.6 | 749 | 39 | 278 | 47 (17%) | 48 |
| one edge for the tightest 1% | 1.0 | 8555 | 124 | 843 | 36 (4%) | 169 |
| `--ripple 1`, sized by place | 0.75 to 3.7 | 3032 | 99 | 654 | 15 (2%) | 135 |

Valid, no free edges, p99 0.095 mm, worst place 0.21 mm (bound 0.3). Of
the 135 s the scaled copy takes 26 (30 local/global rounds on the 265,000
triangle mesh) and the bending ladder 34.

Two things the first try got wrong. The scaled copy is an immersion: its
sheets pass through each other, and 46 of 3037 quad corners were carried
back to the triangle closest on the wrong sheet, which put 53 cage edges
across the part and left the fit 0.34 mm off; a corner whose closest
triangle faces away from its quads now takes the closest that faces their
way (fit p99 0.012 mm). And the size may not change fast: at 0.25 mm of
edge a mm the cage had 1570 faces but 236 star points (valence up to 12)
and folds; at 0.1 (`subdsize.GRADE`) 153, fewer than the even cage's 192
before cancelling.

On a part whose mesh is noisy the rule asks for more than the cage may
have: an optimized arm link's marching-cubes ripples and 1 mm pinholes
read as curvature and ask for 0.15 mm edges, 33,000 faces. The finest
places are then raised until the cage fits 0.8 of the face limit (1.57 to
2.0 mm there, nearly even; coarser everywhere instead put edges wider
than its members and Instant Meshes left holes of 80 to 376 sides at
every density). That run is valid (9705 cage faces, 1442 STEP faces,
364 s against 410 s and 1672) but no fairer: 374 faces fail (26%; 23%
by default) and 9 places stay over the 0.3 mm bound (worst 0.62). The
ripple there is the mesh's, which `loadpath resurface` fairs.

What is left on the pebble are a few hundredths /mm of ripple where a flat runs into a
rim (the curvature steps there in the input, and the bending fairing
overshoots a step).

Tried and dropped: the fairest cage inside the tolerance as a quadratic
program (least change of curvature along the limit surface's parameter
lines, every limit point and mesh sample held within the tolerance, each
control point moving along its normal; multiplier method, then an
interior-point method, checked against SCS). At the default density the
ripple is the bicubic's own and the program takes 47 failing faces to 45.
At the fine density the tolerance is a tenth of a cage edge, the frozen
normals no longer hold (energy predicted 191, measured 309 after the
move), it took 7 minutes, and it left 68 failing faces where the bending
ladder leaves 36.

## Not yet

- Adaptive density for the first cage: measured, and not a lever on
  patches (2026-11-24). Instant Meshes has no sizing field, so it was given
  one by laying it on an as-similar-as-possible copy of the surface (each
  edge scaled by the size wanted there, local rotations free; a constant
  size reproduces the plain cage exactly) with the size from the last
  cage's own per-face error (eroded, then diffused). Same tolerance, same
  machine:

  | | cage faces | star points | p99 mm |
  |---|---|---|---|
  | arm link, uniform | 6369 / 4749 | 267 / 254 | 0.098 / 0.158 |
  | arm link, adaptive (15 mm smoothing) | 4231 | 275 | 0.111 |
  | pebble, uniform | 3140 / 4641 | 82 / 85 | 0.118 / 0.071 |
  | pebble, adaptive (6 / 12 mm) | 3093 / 4635 | 106 / 108 | 0.106 / 0.076 |

  A third fewer cage faces on the arm link, none on the pebble, and never
  fewer star points: a size that changes over the surface is a curved
  metric, and the cross field pays for that curvature with singularities
  (Gauss-Bonnet), about +25 on the pebble; a rougher size field doubled
  them on the arm link (267 -> 496). Star points, not cage faces, set the
  patch count (about 2.4 per star point), and on the arm link they sit
  near the floor its genus sets (Euler -32: at least 128 five-valent
  points) times two. What is left on patch count is laying out fewer
  rectangles per star point and cancelling more pairs, not sizing.
  Scripts: project files `surface/adaptive/`.
- Slits and bridged holes more than one face deep or with outlines of
  different lengths on their two walls are joined one face pair at a time,
  or left to the old route.
- Zebra stripes still wobble on large flats of field parts: the fit follows
  the marching-cubes mesh's small ripples within the tolerance.
- Sharp creases on an organic body (a generated mesh's hard rim) are
  rounded to within the tolerance, not kept as creases.
- A hole through a web thinner than the faces over it (the wrist link's
  2.6 mm hole in a 1.1 mm web) is cut or not depending on the cage
  Instant Meshes lays: on one lay the two faces over its mouths are a
  4.2 x 1.9 mm face against a 0.8 x 1.8 mm sliver and the cut folds the
  surface; on another (run alone, 2026-11-24) both holes cut cleanly,
  12.8 min, 1296 STEP faces, max 0.26 mm. Refining the two mouth faces
  and setting them on the hole's rim before the cut did not open the bad
  lay (project files `surface/thin-web-fitted-mouths-attempt.patch`).
  The 46 min wrist link run was another job sharing the machine plus a
  lost try with finer spots.
- A coarse first cage can come out with holes round thin members; the
  density search then steps finer (2.5x) until it closes.

## From your own cage, and cage edits by region

`loadpath.cagestep` skips the fitting: `cage_to_step(Cage(V, Q, sharp=creases), "out.step")`
writes the patches on a closed all-quad cage's limit surface (a creased box
cage gives 6 faces and 64,000 mm3 exactly). `faces_in` and `inset_region`
select and inset the faces inside an outline drawn in a view, and
`insert_loop` splits the strip of quads a curve runs along and pulls the new
loop onto the curve, reporting how far it is from the curve and how much the
surface moved. Cages must be closed; see the module docstring for the
assumptions.
