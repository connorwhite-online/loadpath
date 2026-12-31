# Ground-truth evals

One suite for the question "is the answer right", on real designer CAD with a known answer, graded the same
way whatever the case tests. It extends, and does not replace, `python -m loadpath.evals.run` (strength, fit and
printability cases in `loadpath/evals/cases`), the held-out benchmark (`loadpath/evals/heldout`, never tuned on)
and `loadpath.benchmarks.resurface_bench` (analytic forms).

```
pip install -e ".[render,step,surface,exterior,crosscheck]"
python -m loadpath.evals.truth.fetch --list              # sources, licences, what is cached
python -m loadpath.evals.truth.run --tier fast           # offline, about a minute
python -m loadpath.evals.truth.run --tier full --out truth-out
python -m loadpath.evals.truth.run so101-under-arm       # one case
```

Results: `truth-out/results.json` (one row per case) and `results.md`. Compare with a committed baseline:
`--baseline loadpath/evals/truth/baseline.json --gate regressions` (a case that passed and now fails, or a
to-truth error more than 10% worse). The GitHub workflow `Ground-truth evals` runs the fast tier on pushes that
touch the resurface code and either tier on demand.

## Where the data comes from

The wider catalogue of real open models by application, with links, licences and what is pinned versus only listed, is `docs/BENCHMARK-MODELS.md`.

`loadpath/evals/truth/manifest.json` lists every source: URL, licence, sha256, units, real size. Nothing is
committed: `fetch.py` downloads into `~/.cache/loadpath/truth` (`LOADPATH_TRUTH_CACHE`) and refuses a file whose
sha256 differs (a moved upstream file is a new answer key; re-pin on purpose with `fetch --pin`). Only sources whose
licence allows public use are in the manifest by name (`publicOk`). Pending, not fetched: Framework Laptop 16
(CC-BY-4.0, two zips, format unopened) and OpenArm (CERN-OHL-S, Google Drive). Stealthburner is downloadable but
has no case until its fan duct is split from the 1.4M-triangle assembly. Licences ruled out and why:
(working files, not in this repo).

## What a surfacing case does

1. The STEP is the truth (`answerkey.truth_mesh`, mm).
2. Its signed distance is built and handed to `benchmarks/generated.degrade`: melt, lumps, warp, grid and jitter
   sized as a share of the part, as a generator (Tripo, Meshy) would hand it over. Cached per case, level and seed.
3. `loadpath.resurface` runs on the degraded mesh.
4. `grade.py` measures the result against the STEP and against the input.

Gates (fail a case): the STEP is one closed valid solid; the result is no farther from the truth (RMS, both ways)
than the input was. When resurface sealed its input, the truth and the input are sealed by the same rule (the
result's seal pitch and limit) and the distances are skin to skin: an exterior skin is not graded on the ports,
boards and inner walls of an open answer key ("...Open" in the row keeps the unsealed numbers). Targets (tracked, never fail a case): Class-A (`classa.check`), 60 s end to end, faces, wiggle
faces, p99 to truth, deviation to the input (what a user sees).

Assumed, and the reason the numbers are not a claim about real Tripo meshes: the degrade's sizes are
`generated.LEVELS`, set by eye, not measured. A real generated mesh is the stronger test (below). The STEP's
tessellation chord error is far below the lumps added.

## Adding a real Tripo or Vizcom mesh made from a STEP

This gives a real generator's error against a perfect key.

1. Pick a source in the manifest (or add one with its licence). `fetch` it, then render 4 views (front, side, top,
   three-quarter) from the STEP with any renderer; flat grey shading is enough, same framing, white background.
2. Upload the views to Tripo or Vizcom, download the mesh (GLB or OBJ). Keep the generator's name, version and
   date.
3. Put the mesh and the 4 views in (working files, not in this repo)<source-id>/` (or any folder).
4. Register the mesh onto the STEP in millimetres: the generator has no real scale or pose. Scale to the
   manifest's `realSizeMm`, then ICP (`trimesh.registration.mesh_other`) and save the registered mesh.
5. Add a case with `"source": "<id>", "kinds": ["surfacing"], "noisy": "<registered mesh path>", "generator":
   "tripo-3.0 2026-12"`. The key is then the STEP and the input is the real generator's mesh; the grade is the
   same: closer than the input, valid, Class-A, time. Commit the mesh only if the generator's terms allow it;
   otherwise keep it in project files and give the path.

## Strength, fit and printability

A case with `"eval": "<name>"` runs `loadpath/evals/cases/<name>.json` through the existing runner; its checks are
filed under strength (safety factor, deflection, buckling, mass), fit (clearances, keep-outs, preserved
geometry, closed bores) and printability (members, creases, overhang, process wall, trapped volume). Physical
truth (broken calibration coupons, published break tests) joins the same table as cases with measured
`expect` values; none is in yet.

## Baseline (mouse and Flipper 2026-12-14, main ae9b7db + this suite; the arms 2026-12-22)

| case | s | to truth rms (input) | p99 | faces | Class-A |
|---|---|---|---|---|---|
| synthetic-mouse | 26 | 0.128 (0.376) | 0.40 | 38 | no, 1 wiggle |
| so101-under-arm | 163 | 0.413 (0.423) | 1.20 | 1269 | no, 20 wiggle |
| so101-upper-arm | 167 | 0.434 (0.469) | 1.43 | 1244 | no, 10 wiggle |
| flipper-one | 527 | 1.502 (0.925) | 4.97 | 738 | no, 202 wiggle |

Parts with holes pass since 2026-12-22. Until then the under arm ended farther from the STEP than the lumpy mesh it
was given (0.59 against 0.42 mm RMS, p99 2.3 mm; the upper arm 0.488 against 0.468), for three reasons, none of them
the smooth skin itself, which away from edges was already closer than the input (0.26 against 0.37 mm):

- a ball sealed any closed mesh with a hole through it, shutting 10 of the arm's 20 openings. Only open or
  many-shelled meshes are sealed now;
- a quad cage has no quads to spare for a 3 mm hole. `bores.py` reads the holes (18 of 18 on the STEP's own mesh and
  on the lumpy one), fills them for the fit and cuts them back out as exact cylinders and prisms;
- a mirror was held across ends that differ by a 2-7 mm chamfer and pad, under the shape gate's bound, and averaged
  each with the other (0.10 mm RMS of the loss). `whole_symmetries` now refuses a mirror by the size of the places
  that miss it.

What is left: the margin is thin (3% and 8%; p99 still 4-7% over the input's), and it moves with the quad layout drawn,
which moves with the processor or with 1e-6 mm of jitter on the input. Ten layouts of the under arm: 0.39 to 0.43 mm,
median 0.40, nine closer than the input and one level with it (0.425). Two of the ten leave 1 and 3 of 2000 faces
folded, for which the do-no-harm rule used to swap in a copy of the lumpy input (0.433, red on some CI machines).
`fairfit._unfold` solves such a spot again alone, with the least smoothing over the mesh's own data that opens it; its
first version smoothed without the data and flattened 285 mm^2 beside a lug (0.514 mm, now 0.415). Leaving faces that lean away from their region's surface out of the fit's targets was tried: 2%
better on the arm, 3% worse on the mouse, not kept. At these lumps a 3.4 mm square hole reads as a round one. The
smooth mouse is unchanged at 0.128 mm and improves threefold. The Flipper One
(tracked failure, main 2026-12-14) fails it worse: 1.50 against 0.93 mm RMS, 34 kink and 26 G1 edges, 8.8 min. Its
skin is 85% planes by area but fragmented (453 STEP faces hold 90% of it, a median face smaller than one lump
wavelength), so a smooth cage melts real edges. Snapping the degraded skin onto each true STEP plane (the faces
known from the key, an upper bound on any segmentation) would take it from 0.50 to 0.34 mm RMS and p99 1.30 to
1.09 mm; planes found from the mesh alone (normal turn at the melt scale, plane region growing) reach 0.48, because
regions grown at the lump amplitude follow the lumps and regions grown across them leak. Other full-tier
cases have no baseline yet (`baseline.json` holds what has been run).

### Parts of flats and cylinders (2026-12-22)

`resurface` first tries to read a part's own flats and cylinders and build the solid from them (`primitiveread.py`,
`primitivesolid.py`); what it declines goes to the cage as before. Copies differ by 1e-6 mm of jitter. RMS to the truth
both ways, 60,000 samples each, mm; times on 4 shared cores, two or three runs at once for the new route, so they are high.

| input | copies built | new (range) | cage | input | faces, new / cage | s, new / cage |
|---|---|---|---|---|---|---|
| under arm, level "measured" | 4 of 4 | 0.037-0.040 | 0.092 | 0.042 | 259-288 / 520 | 82-113 / 281 |
| upper arm, level "measured" | 3 of 3 | 0.043-0.044 | 0.106 | 0.047 | 322-325 / 624 | 96-140 / 321 |
| box with a leg (`tests/test_cage_growth.py`), "typical" | 3 of 3 | 0.241 | 1.389 | 0.927 | 8 / 74 | 5 / 77 |
| mouse, "typical" | declined | | 0.139 | 0.376 | 38 | 50 |

The cage column is one copy each. An earlier state of the code, before surfaces narrower than the mesh shows were
dropped (`thin`, `facets`), built 10 of 10, 6 of 6 and 8 of 8 copies with the same errors to 0.003 mm. "Measured" is `answerkey`'s level read off a real generated truck. At "typical" both arms are
declined, so the table above stands for them.
What decides whether lumps this large may be read as flats is `PROVEN`, set between the box's 0.94 and the mouse's
0.63-0.73 (five lots of lumps): a smooth product with a larger flat base than the mouse's is the case to watch.

### Partial panel correction on the SO-ARM101 arms (#147)

For a noisy machined part with too little evidence for an exact layout, try
`resurface(meshprimitive.denoise_primitives(m), source=m)`. Only regions accepted by
`primitiveread.trusted` supply motion. The rest contribute zero to a spatial average over one median edge
length. The assumption is that nearby points share a correction, even across sliver triangles.
The cage still fits the working mesh and the original remains the shape reference. This is opt-in.

Typical noise, seed 0, cached STL from `key_for`, 30,000 samples each way with `grade_surfacing`,
4 shared CPUs and 16 GiB. Both written solids passed validity and shape checks. Neither reached Class A.
The correction took 35 s on the upper and 52 s on the under arm. Runs overlapped, so times are for context.
The upper arm used more faces (326 to 626) and more had ripple. The under arm went from 1066 to 1330 faces.

| Arm | Input RMS (mm) | Corrected mesh RMS | STEP RMS before → after | STEP p99 before → after | Ripple faces before → after |
|---|---:|---:|---:|---:|---:|
| Upper | 0.4715 | 0.3826 | 0.4394 → 0.3957 | 1.4636 → 1.3511 | 40 → 87 |
| Under | 0.4230 | 0.3410 | 0.4020 → 0.3433 | 1.1590 → 1.0958 | 51 → 24 |

### Rounds that turn corners (#146, 2026-12-31)

Where a plane meets the end of a cylinder, their two tangencies leave one unknown, the radius of the rolling ball.
Fit it to the inside of the blend. Use the torus to guide the shared trim curves, keeping their ends fixed. The
STEP still uses a spline there because the adjoining faces do not all meet one exact torus within the edge tolerance.

SO-ARM101 on four shared EPYC 9V74 cores, 16 GiB. The manifest's "typical" cases go through the cage. To test
this route, use the same sources with `truth.run.key_for` at level "measured", seed 0, and reuse the same noisy
mesh before and after. RMS and p99 are `grade_surfacing` in mm (30,000 samples each way). On the reopened STEP,
sum `classa.face_metrics` extrema over the same baseline faces both times. Identify those faces by sampling
200,000 points by area on each STEP (0.02 mm tessellation, seed 0), assigning each reference point to the
nearest output sample, and taking faces where most assigned points come from reference tori. The face order
stayed the same. No reference data enters the fit.

| arm | RMS | p99 | extrema | faces over limit | faces in solid |
|---|---|---|---|---|---|
| under | 0.0403 to 0.0402 | 0.1615 to 0.1649 | 40 to 36 | 8 to 7 of 18 | 266 |
| upper | 0.0426 to 0.0423 | 0.1652 to 0.1628 | 51 to 51 | 8 to 8 of 24 | 304 |

The under arm's 15 joins beside the three guided blends went from 32.5° to 21.1° worst normal change and
0.0737 to 0.0235 mm worst gap. More joins now fall below the 10° crease cutoff and are graded for continuity.
The whole part still fails Class A. Its reported G0 and G1 failures rose from 48 and 61 to 52 and 65.
The small RMS differences are within sampling variation.

### Clean shells with creases (2026-12-23, refit 2026-12-25)

Three plastic bodies of the pinned `ploopy-mouse` STEP, tessellated and rebuilt by `resurface` (`creasedread.py`). Distances to
that tessellation, mm, both ways; three jobs at a time on 4 shared cores. "Off the designer's" is against the STEP's own
surfaces, where the skin bends gently and over 1 mm from any edge: the angle between the two normals, and the distance.

| body | faces | RMS | p99 | max | s | off the designer's: median, p90 | mm RMS |
|---|---|---|---|---|---|---|---|
| top shell, genus 3, 3.4 m of sharp edge | 250 | 0.018 | 0.064 | 0.33 | 669 | 0.17, 1.02 deg | 0.0156 |
| part 4, 14,030 facets, mostly flat | 174 | 0.012 | 0.050 | 0.25 | 238 | 0.00, 0.00 deg | 0.0024 |
| button cover, long slots with rounded edges | 154 | 0.015 | 0.049 | 0.22 | 700 | 0.20, 0.69 deg | 0.0124 |

**Clean shell read time (#148).** On a four-core Xeon Platinum 8573C cloud quota, the three
MousePlasticParts bodies (zero-based indices 2, 3, 4 from `cadimport._bodies` at default tolerance)
ran concurrently, each pinned to one CPU. After `canonical` and `untangled`, mean seconds in
`creasedread.read` with imports warm (new, old, old, new against 20a3f766) went from 64.6 to 54.2,
92.0 to 80.1 and 108.9 to 86.1. Times varied substantially between runs. Sorting edge pairs once,
computing each region width once per split pass and reusing the CAD projection tree left points,
triangles, labels, held vertices and facet sizes byte-identical on every run. The 145, 105 and 194
regions entering the fitter exclude later repair splits. These times exclude fitting and grading.

The same day's first version had 243, 133 and 154 faces with the same distances to the mesh, and passed on those. In zebra
stripes beside the designer's, same camera, it was visibly wavy everywhere: 0.21, 0.00 and 0.24 degrees at the median, 1.33,
0.35 and 1.16 at p90. **Distance does not see waves; look at the stripes.** What made them, each found in the stripes:

- The fit copied the mesh's flat facets. The smooth surface under them is recovered first (`unfacet.unfacet`).
- One stiffness for a whole skin: a tight spot made all of it soft. Now it lets go round the spot only (`_calm`, `_graded`).
  Without the second, 8 of the cover's 24 biggest fits still fell back to the old way.
- Sharp edges were kept as chords, and the skin rippled in from them (`unfacet.bowed`).
- Flats that lead smoothly into a shallow bend were one face with it, and dented (`creasedread._grounds`).
- Where two faces join smoothly both leaned to the mean normal; now the one that bends more does (`settle`).
- A cut between a skin and a rounding was held like an edge, though it is only a row of mesh points that lie off the surface by
  what their facets sag. Each skin is now fitted again past such cuts and the points go onto it, no further off their facets than
  `unfacet` allows (`_eased`, 2026-12-25). It stays one face, so nothing new is joined.
- That second fit first began anew, and calm skins came out worse for it (the top shell's p90 rose from 1.08 to 1.17 degrees): one
  landed on a net half as fine though next to nothing had moved. It now goes on from the first, on its net (`_again`).
- Which borders are edges was guessed from how far the facets turn, and a coarse rounding turns them as far as an edge. The reader's own
  record of the CAD mesh's sharp lines says it now (`held`): borders on such lines turn by over 10 degrees on the designer's surfaces along 97 to 100% of their length, others along 1% at most.
- A border's curve was kept from an earlier repair round though the region beside it had since been cut finer: up to 0.08 mm off
  at the tip of the cover's right slot, which dented the skin (`Shell.edge`).

What the last four changed together, before and after, angle to the designer's normal, median and p90:

| where | before | after |
|---|---|---|
| band beside the cover's left slot | 0.61, 2.70 deg | 0.37, 1.51 deg |
| end of the cover's right slot | 0.63, 2.62 deg | 0.39, 1.15 deg |
| top shell's flank | 0.48, 1.67 deg | 0.26, 0.96 deg |
| top shell, whole | 0.18, 1.08 deg | 0.17, 1.02 deg |
| unrelated: Amazing Hand wrist (`amazinghand-r-wrist-interface`), curved ground | 0.34, 4.78 deg | 0.34, 4.77 deg |

In the stripes the slots' ripples and the flank's jog are gone. Left: a patch of a few mm on the top shell where a skin meets the hinge, and
roughness in the tight roundings themselves. The wrist has few such cuts: it shows no harm, not a gain. Tried and dropped, on the whole
table: weighing neighbours that lean to one normal by their width (top shell worse), and letting the skins that ran on lead (wrist worse, 5.12 degrees). Two bodies of the Voron Stealthburner and the reCamera frame were tried too: declined before this change.

`loadpath surface-check` counts, first version, now and the designer's own: wavy faces 85, 57, 8 (top shell), 35, 37, 0 (part 4), 49,
39, 15 (cover); joins that miss in place 162, 134, 40; 29, 73, 13; 116, 98, 53. None has a class, the designer's included.
Part 4's rise is its new flats, which meet more neighbours. Pictures: (working files, not in this repo), the refit in `refit2/` beside it.

The cover is measured against the solid its mesh encloses: the designer's own runs through itself along one slot.

The cage gave the top shell 1,840 faces, or 1,862 with its creases, and no clean STEP: the creases caught 1.0 m of the
sharp edge, in pieces with 340 loose ends, and 935 of the 1,109 broken joins ran into one of those ends.

### Interrupted creases on a generated shell (#149)

The typical generated mouse (seed 0, 0.5 mm pitch) has a rounded base. Its ordinary fit stays smooth.
To check crease routing separately, take the 249 points P of the rim from `featurelines.feature_lines`
and mark it sharp. Compare the intact ring with P marked open and with two open arcs P[:125] and
P[125:][::-1]. Use `subd.quad_cage`, h = sqrt(area / actual quads), `subdcrease.network` at h/2 and
`lay_creases` at h with 0.1 mm tolerance. On the 800-quad target (815 actual) both interrupted inputs
went from 0 to 288.99 mm laid, matching the intact ring on 82 edges with zero loose ends.
The 400 and 1200 targets (412 and 1264 actual) still refuse all three inputs because moving the row
would fold a face. This checks joining detected fragments within reach. Missing lines and wider gaps remain open.

## Strength cases on imported CAD (`"import"` in a case)

A case with an `import` block runs `loadpath.cadimport` on the pinned part (design space = the part as drawn), takes
the supports and loads written in the case, runs the study and checks `expect`. The case's `physics` text says
where every load came from; no load is a round placeholder. First case: `so-arm-base-mount-stall` (shoulder servo
stall torque over the measured lever). **Its first run is not recorded yet**: on the 4-core cloud box the solid-part
verify took 70 s at 5.9k cells and the whole `--tier fast` run had not finished after 35 minutes, so treat it as a
performance target, not a pass/fail result, until a run is logged here.

`voron-umbilical-mount-chain` (Voron Trident cable mount, 3.0 N from an assumed 0.15 kg bundle at 10 m/s^2 plus
gravity): first recorded run 2026-12-22 (coarse tier, 4-core cloud box, log and row in (working files, not in this repo)): PASS in 1424 s, safety factor 7.33 (goal 2.0), buckling 53, mass 1.26 g (-93.6% of the part), 2.4% volume fraction, min member 1.09 mm. The optimizer itself took 1.0 s of those 1424 s: about 215 s before the first optimize line, an `outcome` stage from 582 s to 1398 s, and a tet confirm 990-1329 s. A first attempt stopped at 15 min had no result because the stage log did not exist yet. The part is
22 x 37 x 77 mm. The first attempt failed at once because `cadimport` wrote a non-watertight keep for bolts a
washer-diameter apart; fixed in the same commit (`test_washers_on_tangent_bolts_leave_a_closed_keep`). The Voron PSU mount
(STL) and the Duck stand have no case: their loads (PSU mass, duck mass) are not stated in the repos, so a number
would be a guess. Add them when a mass is sourced.

`duck-stand-robot-weight` (Open Duck Mini stand, 7.85 N = an ASSUMED 0.8 kg robot built up from its servos, printed shell, 2S pack and Pi Zero 2W, since no repo states a mass) was blocked by the keeps `cadimport` wrote; the stand imports closed since 2026-12-22 (table below), with its ten solids joined into one, so the interface ids in the case need reading again before it runs. It keeps no tier until then. The Voron PSU mount has one interface only, so no load can be placed on it; the Mean Well UHP-200R-24 weighs 468 g (RS listing; the plain UHP-200-24 was not found), so a PSU case needs a second preserved region first. The NIST parts are GD&T test pieces with no service load, so a load there would be invented.

## Import table (does `loadpath import` draft a sound study?)

`python -m loadpath.evals.truth.importcheck` imports every pinned source, and every part of a source that is an
assembly, and checks that each mesh the draft writes reads back as a closed solid (the study's own reader, then the
boolean kernel). "Volume off" is how far the design space's volume is from the one OpenCascade integrates on the exact
surfaces, as a mean offset of the surface (single solids only; the chord error is 0.05 mm). An assembly's row sums its
parts; a part gets its own line only when there is something to say. 2026-12-22, 4-core cloud box, other jobs running:

| source | interfaces | all closed | volume off, mm | s | notes |
|---|---|---|---|---|---|
| so101-under-arm | 3 | yes | 0.001 | 2.1 |  |
| so101-upper-arm | 3 | yes | 0.0007 | 0.9 |  |
| so101-base | 5 | yes | 0.0 | 1.2 |  |
| so101-wrist-roll-pitch | 2 | yes | 0.0013 | 1.3 |  |
| so101-rotation-pitch | 5 | yes | 0.0008 | 0.9 |  |
| flipper-one | 15 | 7 of 7 parts | 0.0013 | 10.0 to read and list | each part then up to 5.6 s (flipper-one-body) |
| voron-stealthburner | 118 | 135 of 135 parts | 0.0029 | 22.8 to read and list | each part then up to 11.9 s (stealthburner_body) |
| flipper-zero-body | 0 | yes | 0.0005 | 3.7 |  |
| voron-trident-umbilical-front | 2 | yes | 0.0001 | 0.3 |  |
| voron-uhp-mount | 1 | yes | None | 0.1 |  |
| voron-sb-rapido | 7 | 2 of 2 parts | 0.0012 | 2.7 to read and list | each part then up to 1.9 s (SBRapido TH Front) |
| duck-stand | 9 | yes | None | 2.5 | 10 bodies, 1 piece(s). |
| so-arm-4040-base-mount | 2 | yes | 0.0002 | 0.8 |  |
| nist-ctc-01 | 10 | yes | 0.0003 | 0.4 |  |
| nist-ctc-04 | 43 | yes | 0.0005 | 2.2 |  |
| nist-ftc-08 | 3 | yes | 0.0 | 1.0 |  |
| ploopy-mouse | 13 | 4 of 4 parts | 0.0012 | 12.7 to read and list | each part then up to 6.5 s (MousePlasticParts) |
| ploopy-mouse: MousePlasticParts | 9 | yes | None | 6.5 | 7 bodies, 1 piece(s). 1 face(s) have a boundary that crosses itself in the file: closed, but check the part's shape there |

Before (main 40f4832) 6 of 17 sources failed, and the Stealthburner assembly took 519 s to do so. Read whole
(`--part all`, 455 solids) it now comes out closed in 60 s. None of the causes was a gap in the files:

- faces were joined by position to 1e-6 mm, while real files hold edges to 0.004 mm and worse; they are now joined
  through the edges they share (`loadpath/breptess.py`);
- the triangles of no area across such edges were dropped, which opened the mesh (NIST CTC-04: 264 dropped, 264 open
  edges);
- OpenCascade's mesher returns nothing, without an error, for some valid faces (0.4 mm chamfer cones and slits of no
  area on Flipper One and the Stealthburner), or stops short of the face's edges; those are triangulated here;
- bodies touching on curved faces were joined as meshes (Duck stand, 10 solids); joined exactly now where that is quick;
- an STL kept triangles flattened by its own float32 rounding, which read back as open edges (the Duck stand's and
  the Flipper rail's keeps).

What is left: one face of the Ploopy mouse (MousePlasticParts, body 5) has a boundary that crosses itself in the file.
It closes and warns; that body is 0.4% under the volume OpenCascade reports for it, itself unsure there.

## Loaded-case first results (coarse tier, 4-core 16 GB cloud box, 2026-12-22)

Cases with an `import` block; logs and rows in (working files, not in this repo). One case at a time: two at once ran the box out of memory and killed a worker.

| case | load and source | result | s |
|---|---|---|---|
| voron-umbilical-mount-chain | 3.0 N, assumed 0.15 kg bundle at 10 m/s^2 + g | pass, SF 7.33, 1.26 g (-93.6%) | 1424 |
| so101-rotation-pitch-stall | STS3215 stall 2.94 N.m as a moment about the lift joint axis (part Z, from the repo's URDF) on the lift servo's four screws (face-0-mount); held at the pan horn bolts (face-3-mount) | pass on the fixed import, SF 34 at 77.5 g (-9%); on the way SF 27-37 at 75% fill. The optimizer ran 0 s in the delivered row (it delivered the near-solid design space), so mass is NOT lean: not checked why. Pairing of the two faces is read from hole sizes, not an assembly STEP; the held/loaded swap was not run (one case at a time, 22 min). Needs LOADPATH_WORKERS=1 on the 16 GB box (default pool ran out of memory) | 1350 |

Rotation/pitch near-solid delivery, read from the stage log ((working files, not in this repo)): the search's outcomes at 30% and 39% fill read SF 8 to 35 (about 25 to 35 g) and the constrained stage reached 8.07 g at SF 2.45, buckling 5.09, yet the delivered part is the 77.5 g block (iterations 0). Which candidate fails the pick (a process check, a tet confirmation, or the choice rule) is for the speed thread's search; the row now shows mass against the solid block so this cannot read as a clean pass.
| voron-uhp-mount-psu-weight | 2.30 N = half of 0.468 kg x g (UHP-200R-24 listing) at the far end | SF 0.0 was the runner's fault: the load patch (a 6 mm box at the far corner) holds ~1/3 of its volume as material, and the optimizer removed it at some fills. The patch is now a preserved region. Rerun: every outcome SF 6.1 to 10.6 (1.23 g at 18% fill, SF 6.11), no 0.0; the run still hits the 1800 s box limit before the method stage ends (speed thread's job) | 1800 |
| so-arm-base-mount-stall | 109.5 N = stall torque over the 26.86 mm lever | no clean result: killed by out-of-memory at 2346 s; the search had settled near 7.9 g (20% fill) at SF 2.0 | 2346 |
| so101-wrist-roll-pitch-stall | STS3215 stall 2.94 N.m both directions at the horn bolts, reacted by the servo body in its pocket as a push-only seat plus the servo screws held (servo body placed from the URDF poses) | goal set from the real bracket: drawn part (35.4 g, PLA) reads SF 1.308 under this model, so the goal is 1.30 (was 2.0; fixed before the run). One run, coarse tier, 1 worker: stopped at the 1750 s limit with no row. Search outcomes: 30% fill SF 0.50, 60% 0.76, 70% 0.91, full 1.31 (35.4 g, tet-confirmed margin 1.11); the constrained stage was not reached. So no lighter part was found: the drawn bracket sits at its own limit in this load model. Rerun 2026-12-25 (main 5c96a665): the servo seat now bears on its whole pocket wall (3,589 nodes, was 52 at the bosses); the solid reads 1.285 on the optimizer grid and about 1.22 on the tet mesh, under the 1.30 goal, and the optimized designs read about 0.26 at 30-70% at a 1.2 mm lip beside the pocket near (17, 12, 4.5). Trying the constrained method after a failed search (`LOADPATH_CONSTRAINED_ON_FAIL=1`) took 689 s to 9,293 s and found no passing part (best 12.3 g, SF 0.71). Kept as an honest failure: design space and goal unchanged. Log in (working files, not in this repo) | 1750 |

`tip` loads (voron-uhp, wrist roll/pitch) are placed by the runner: the load lands on the design-space vertex farthest from the support face and acts along the part's thinnest axis, F = T / lever.
