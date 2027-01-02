# Speed log

Goal (Connor, 2026-12-03): make end-to-end design runs 100x faster, measured, with
results physically equivalent (same pass/fail, safety factors, masses inside noise).
Every step below records what was timed, on what box, and the accuracy check.

Box: 4-core, 15 GB cloud container, coarse eval tier (`python -m loadpath.evals.run
--tier coarse --jobs 1`), a long baseline run beside it using one core.

## Baseline (coarse tier, main d380eae)

The coarse tier is hours, not minutes: ~6 h for the first 10 of 22 cases at one case at a time.
Per case (wall): arm-link 421 s, arm-link-cast 444, bell-crank 373, arm-link-driven 1066,
enclosure-band-pod 423 (7 min), desk-hub ~7 min, remote ~20 min, smart-button 42 min,
speaker 2 h 23 min, tool-grip > 1 h. Enclosure cases are most of the time.
Profile of arm-link (py-spy, all three pitch-start processes): SIMP optimize 2%, verify_part
23% (hotspot submodels 11%), tet cross-check 22%, reconstruct 9%. ~6 outcomes per search x 3
pitch starts for one delivered part.

## Step 1: exact SDF sign without ray casts (shapes.MeshShape._side)

Profile of enclosure-tool-grip: 85% of the time in trimesh ray parity inside
`MeshShape.exact_sdf` (the enclosure split's cut check). The sign near the surface now comes
from the closest feature's angle-weighted pseudo-normal (Baerentzen and Aanaes 2005): exact for a
closed manifold, no ray casts.

- Accuracy: 0 sign mismatches against `mesh.contains` on box, sphere, capsule, torus
  (8000 points each, half within 0.05 mm of the surface); tests/test_shapes_sign.py.
  47 enclosure and sharp tests pass.
- enclosure-smart-button, coarse: 2520 s -> 469 s (5.4x). Same result: pass, 8/8 checks,
  6.02 g, worst SF 2.52 (baseline 6.02 g).
- Note: py-spy attached to a case run can segfault its check subprocess; profile with
  `py-spy record -p <worker pid>` instead.

## Steps 2 and 3: leg settling and the SDF grid sampler (committed with step 1's follow-up)

- `enclosure._settle_legs` evaluated every trial path in full (up to ~100 path checks of
  thousands of points over hundreds of poses). Each trial now stops at the first pose deeper than
  the limit the decision compares against, and the poses of the legs ahead of the trial leg are
  evaluated once per prefix. Decisions are the same comparisons, so the chosen legs are the same
  (tests/test_settle_legs.py against the old code: equal on 6 scenes, 1.7x faster there).
- `trilerp.sample`: `map_coordinates(order=1, mode="nearest")` compiled and threaded
  (bit-identical to scipy on float32 and float64 grids, 4-5x faster per call). Used by
  MeshShape, the grid shapes in shapes.py, and enclosure._GridShape.
- Side by side on one box, same load (old d380eae vs new), enclosure-remote, coarse:
  2381 s -> 2093 s (1.14x), identical result (58.37 g, 8/9 checks, SF 3.31). This case is
  not bound by the split's SDF work: its time is in reconstruct's grid SDF evaluation of
  composite shapes (Boolean / Shell / Offset / Sweep), which the sampler helps only in part.
- enclosure-band-pod: 245 s vs 238 s (no change, not SDF-bound).
- Lesson on measuring: timings of the same case differed 1.6x between baseline hours
  (1200 s early, ~2000 s later) on this shared cloud box, so only runs side by side count.

## Step 4: the solver gap on Apple Silicon (found 2026-12-03)

Same case, same code (6490d42), arm-link-driven, full tier, first outcomes: the cloud box
(x86, PARDISO) 0.30 -> 55.0 g SF 22.9 at 93 s, 0.194 -> 43.5 g at 199 s; Connor's iMac (M1, no
PARDISO: SuperLU up to 9k dofs, AMG-CG above) the same outcomes at 2408 s and 7381 s. 26x and
37x slower, same designs. pypardiso is x86-only, so everything above 9k dofs on a Mac ran AMG-CG.

Factorization of a hex8 stiffness (bench/direct_backends.py, cloud box, 1e-3 soft cells):

| dofs | SuperLU | PARDISO | cholespy (CHOLMOD) | AMG-CG, 3 solves |
| --- | --- | --- | --- | --- |
| 12.7k | 0.87 s | 0.48 s | 1.78 s | 14.6 s (200 its cap) |
| 54k | 19.1 s | 1.33 s | 40.7 s | 59 s (not converged: 5.9e-1) |
| 144k | 238 s | 6.5 s | 289 s | - |

cholespy is a dead end (slower than SuperLU). Apple's Accelerate sparse LDL^T (macldlt) is
the candidate: `loadpath/macfactor.py`, chosen by `direct.backend()` as "accelerate" where
PARDISO is absent and macldlt installs (extras `fast` and `crosscheck` on arm64 macOS;
LOADPATH_NO_ACCELERATE=1 turns it off). Sizes in direct._SIZES["accelerate"] are placeholders
until measured on the Mac.

Accelerate first A/B on the iMac (arm-link-driven outcome 1, 072bcd4 with placeholder sizes
60k/150k dofs): 2408 s -> 2248 s (6.6%), design the same to 0.03% mass. The benchmark's 6-24x
factor speedups did not reach the case. A no-PARDISO run on the cloud box (same fallbacks as the
Mac: SuperLU then AMG-CG) samples at 85% in `fem.Solver.solve_many` AMG-CG inside verify's analysis
(`_verify_part.solve`), whose system is above the placeholder `large` size; PARDISO takes it
direct (up to 450k dofs). Accelerate's 8.4 s at 144k dofs (M1) against PARDISO's 6.5 s (cloud)
says the same sizes fit: set to (110k, 300k, rescue 450k), with a memory guard of 10 kB/dof
against 60% of the free memory (no analysis-first size query in macldlt).

## Step 6: Accelerate at the other PARDISO-only sites (Apple Silicon)

The iMac's whole arm-link run took 3240 s, 2740 s of it in the voxel confirm (and the tet
cross-check's seated/coarse factors and the buckling block solves, all gated on pypardiso, fell to
AMG-CG / SuperLU). `macfactor.factor` now stands in for `_Pardiso` at crosscheck._seated_factor,
crosscheck._coarse_factor and bucklingopt._factor where macldlt is installed (memory guess
10 kB/dof against the same budget). Same factorization of the same matrix, so no design changes
expected; timing and design A/B on the iMac pending.

## Step 7: the confirm's multigrid stalls on cut cells; one factor instead (main 08995f8..)

Profile (iMac, stack samples): the arm link's confirm is one voxel/cut-cell check, 173k cells,
622,785 dofs; 84% of its 2710 s is 24 ring-patch solves on the matrix-free multigrid at 1000-1500
CG iterations each (94 s per right-hand side). Captured on the cloud box: without the cut-cell
operator the same solve takes 21 iterations (1.1 s); with it ~1400, and 58% of the leftover
residual sits on nodes touching only cut cells. Smoothing degree, float64, a bigger coarse level
and the plain/strict hierarchies did not fix it. A PARDISO factor of the same matrix: 13 s, 4.3 GB,
eight solves 0.9 s, residual 6e-11.

Change: `direct.VERIFY_DOFS` (1M): a check's grid is factored once (kept in the memo for the check's
other calls) instead of the multigrid, falling back to the multigrid where it does not fit.
Accelerate's factor on the iMac: 24.8 s, 8 solves ~1 s.

| arm-link-driven, iMac | before | after |
| --- | --- | --- |
| confirm step | 2710 s | 40 s |
| whole case | 3179 s | 499 s |
| design | 46.416 g, SF 14.831, defl 0.4589 mm, 8/8 | identical (SF/defl to ~8 digits) |

Cloud: confirm 79 s (case 434 s), 46.49 g, SF 14.64, passes. Mac memory: the guard read only
free/inactive pages (4.6 GB at the check) and refused the 5.0 GB factor twice though the run then
took it with pressure normal (one warn sample, +0.3 GB swapouts); the macOS reading is now floored
at 0.4 of physical memory.

Final iMac check, no override (main 3c32eea): factor taken (budget 5.84 GB, needed 4.98 GB), confirm 41 s,
whole case 523 s (3179 s before), design identical (46.416 g, SF 14.831, deflection 0.4589 mm, 8/8).
Memory: peak RSS 4.76 GB, pressure warn in two samples, never critical, swap flat. Caveat: the floor
lets a factor through whatever is free; one case on one Mac.

## Where the arm-link case's time goes now (cloud, 372 s total)

PARDISO factor calls, traced by caller: 160 s of 372 s (43%), 597 factorizations.
- 85 s, 470 factors: the SIMP loop's per-iteration systems (_solve_any > _solve_safe > _solve): each iteration's
  live cells differ, so there is no analysis to reuse (0.18 s each).
- 24 s, 36 factors: verify's thin-member submodels; 19 s + 11 s: the check grid's one factor (6 solves, once);
  15 s: ringed solves; 4.5 s: buckling.
Sampling (py-spy, 5 Hz) agrees: 29% factor, 12% solve, 10% reconstruct, 9% verify, 7% isosurface, 6% cut-cell grid build.
Ceiling for a candidate screen on this case: it removes whole outcomes (4 here, 70-150 s each), so ~2x at best;
the 100x lever left is per-iteration factor cost in the optimizer.

## Renders: `loadpath.fastrender` (Embree, in process) against three.js in headless Chromium (cloud, 4 cores, no GPU)

Baselines (docs/render3d.py, three.js 0.160 on software WebGL): 3 panels 560x480 of a 31k-face part 3.2 s,
of a 4k-face part 4.2 s (1.3 s of it Chromium start-up; mesh write 0.07 s, PNG resize/save 0.07 s, so the
browser, not the mesh transfer, is the fixed cost). One 1920x1080 panel: 1.5 s; one 3840x2160 panel: 1.6 s.
`render_views` (matplotlib) 0.3-0.8 s warm. That is plain clay: no ambient occlusion, no cast shadow, no ground.

`fastrender.render`: Embree BVH, primary rays, 12 AO + 6 soft key-shadow rays per part pixel, ground
shadow catcher, rim, filmic shoulder; camera/lights/ground from the part's bounds. Shading runs in
262k-pixel slices on a thread pool (numpy releases the GIL). Measured steps on the way, 31k-face part 4K:
26.4 s (ground plane covers the frame: all 8.3M pixels shaded, whole-frame numpy temporaries)
-> 11.7 s (ground limited to 3 half-diagonals, fewer samples on ground) -> 4.7 s (sliced and threaded).
Now: 1080p 1.4-1.7 s, 4K 4.7 s (31k faces) and 6.5 s (4k faces filling the frame).
Honest reading: for a plain clay frame three.js is not slower at 4K (1.6 s); fastrender buys the lit look
(AO, soft shadow, grounding, any resolution without a browser) and is not yet faster. Primary rays take 0.45 s
at 4K; the rest is shading cost per pixel. Next: a preview quality with fewer samples, a numba shader,
and an optional GPU backend; compare against Cycles hero renders before replacing them.
Assumed, not validated against Cycles: Lambert + Blinn-Phong, two-colour hemisphere sky.

### fastrender, second pass: numba G-buffer + edge-aware light spread (cloud, 4 cores, no GPU, warm)

Where the 4.7-6.5 s went: numpy per-pixel arithmetic on millions of pixels, not the rays (zero light rays still took
2.9 s). Now: Embree primary rays -> numba G-buffer (normal, albedo) -> AO and key-shadow rays on every 2nd (final) or
3rd (preview) pixel each way -> numba pass that spreads them to every pixel weighted by normal, depth and distance
(a joint-bilateral upsample, which also takes the sampling grain off) and writes the 8-bit image directly.
4K timings, repeat runs: preview (4 AO + 2 shadow rays) 1.5-1.7 s; final (12 + 6) 2.6-3.0 s; before 4.4-6.5 s.
three.js clay at 4K: 1.5-1.6 s per panel, with no AO, shadow or ground. So the lit look now costs about what a
flat browser render does. Stage times (preview, 31k faces): primary 0.4 s, G-buffer 0.05, light rays 0.3-0.4,
shade/upsample 0.5, PNG save 0.2. First call in a process compiles the kernels (3-5 s; cached on disk after).
Image check against the previous version, same scene: mean abs difference 1.1/255 (0.8% of pixels differ by
more than 12, on silhouette edges); preview against final 1.2/255.
Assumed: the shadow and AO are smooth enough across a surface for the 3x3 normal/depth-weighted spread
(true for clay; a texture with sharp shadow detail would need stride 1).

### fastrender against Cycles, and the GPU question (4K, 3840x2160, part of 4,008 faces, warm)

| renderer | cloud (4 CPU cores) | iMac M1 (8 cores, 8-core GPU) |
| --- | --- | --- |
| three.js clay, no AO/shadow | 1.5-1.6 s | not run |
| fastrender preview | 1.6 s | 1.06 s |
| fastrender final | 2.6-3.0 s | 1.58 s |
| Cycles, 16 spp + denoise | 150 s (CPU) | 48 s (Metal, GPU only) |
| Cycles, 64 spp + denoise | 496 s (CPU) | 115 s (Metal) |

First calls: fastrender 3.4 s on the iMac (numba compile); Cycles 165 s (Metal kernel compile).
Reading: fastrender final is ~30x faster than Cycles-Metal at 16 spp and ~70x at 64 spp on the same Mac, and
~50x faster than Cycles-CPU at 16 spp in the cloud. A Metal backend for fastrender would chase a 1.6 s frame whose
cost is already split between Embree rays, a Python/numba pass and the PNG write, so it is not built. The GPU only
pays for Cycles finals, which need Blender and ~1-2 min at 4K.
Caveat: the Cycles scenes here are not look-matched (smooth shading of every edge streaks flat faces, grey world
background, framing crops the part); only the times compare. Look matching (tone, lights, background) is next.
The iMac was not idle (load 4-10); 4,008 faces says nothing about scaling to large meshes.

## A budget for 100x, from the arm-link-driven case (cloud box, 4 cores, 2026-12-22)

Measured (two runs, `wrap.py`-style timers and py-spy with threads, same design each time: 46.49 g, SF 14.64):

| What | Seconds | Note |
| --- | --- | --- |
| whole case | 356 | confirmed at t=356 (a restart-free run) |
| 4 outcomes (vf 0.30, 0.194, 0.247, 0.221) | 62, 112, 52, 108 | each = optimize (83 iterations, 31 s in the last) + reconstruct + verify |
| confirm (one factor, 623k dofs) | 22 | was 2710 s on the Mac before step 7 |
| search thread's wall: reconstruct / optimizer solves / verify / other optimizer | 33% / 27% / 22% / 7% | flat: the largest single piece (member-hold distance in reconstruct) is ~6% of the case |
| inside the optimizer's solve: factor+solve / assembly+subsystem / sparse add+slicing | 36% / 47% / 10% | Python-side assembly costs as much as the factorization |

What a 4 s run (100x) could afford: at ~0.2 s per solve of a ~100k-dof live system, 4 s is about 20 solves with
nothing else. One SIMP run is 83 iterations (31 s); one reconstruct is ~15 s and one verify ~15 s on this box. So
**one full-resolution outcome alone (optimize + mesh + check) costs ~60 s, 15x the 4 s budget, and the confirm
adds ~22 s.** A 100x run cannot contain even one full-resolution outcome by making the same steps faster: with every
solve free (Amdahl) the case is 1.4x; with solves, assembly and the sparse algebra free it is ~1.9x; reconstruct
and verify (55%) have to shrink as well and are Python/trimesh/scipy-bound, flat across ~20 functions.

Approaches, each with the best factor it could give here and what it risks:

| Approach | Best factor on this case | Risk to part quality |
| --- | --- | --- |
| Faster steps (assembly caches, eigh only where the weight is nonzero, springs slice, numba on the surface distance) | 1.15-1.25x together | none if the outputs match to rounding; each is 3-6% |
| Candidate screen by physics: coarse-grid bisection for the volume fraction, then 1-2 full outcomes with the fine/coarse margin ratio as calibration (margin vs vf is smooth: 0.958, 1.10, 1.34, 1.62 at vf 0.194, 0.221, 0.247, 0.30, ~6.2 per unit vf) | 1.5-2x (4 fine outcomes become 1-2 plus ~4 at 1/4-1/6 the cost) | delivered mass moves inside the search's own 12% pass window; the coarse/fine ratio is a measured number per part, not a constant |
| Parallel outcomes on idle cores (the next bisection candidates at once) | 1.3-1.8x on 4 cores, memory-bound (each outcome holds GBs) | none (same outcomes); more memory pressure |
| GPU for the multigrid and sensitivities | bounded by the 27% solve share: 1.2x here; larger on 500k+ cell grids | none |
| Predict the target mass from physics without a full outcome (strength/stiffness scaling from a coarse solve) | 3-5x if it worked | high: stress concentrations and thin members set the margin, and the margin jumps with layout (the arm link read 0.49 at 30% and 1.30 at 38%); would need a validated surrogate per part class |
| Learned surrogate of the whole pipeline | 100x | no physical validation exists; fails the physics lens |

Honest answer: **100x is not reachable on this case by speeding up or skipping steps of the current algorithm.**
Stacking the safe items gives about 3-5x on the cloud box (0.8 x 1.2 x 1.7 x 1.3 as a rough product), and the
floor of one full-resolution outcome plus the confirm is ~80 s (4-5x). What has produced large factors so far is
removing stalls: the confirm's multigrid at 1400 iterations (68x), AMG-CG where a factorization fits on a Mac (26x),
enclosure SDF signs (5x). 100x per case is possible only where a stall exists, and the way to find those is a sweep of
many different parts, not more tuning of one.

## Step 8: the search steps by the measured margin exponent (LOADPATH_SEARCH_MODEL=0 restores bisection)

Margin goes as the volume fraction to a power (arm link: 1.2). `_margin_exponent` reads it from the two outcomes
nearest margin 1, the unbracketed step uses it in place of the linear 1.05/m aim, and a bracketed step goes to where
it puts margin 1.05, held to the middle 15-85% of the bracket (`_model_step`). Cloud box, nothing else running,
same code, switch off/on:

| case | outcomes | wall s | mass g | SF | pass |
| --- | --- | --- | --- | --- | --- |
| arm-link-driven, off | 4 (0.30, 0.194, 0.247, 0.221) | 444 | 46.49 | 14.64 | yes |
| arm-link-driven, on | 3 (0.30, 0.194, 0.210) | 364 | 45.38 | 13.94 | yes (confirmed margin 1.02) |
| arm-link, off / on | 1 / 1 | 103 / 106 | 54.25 | 19.01 | identical |

1.22x on the case that bracketed; 2.4% lighter and inside the goal. One case moved; the eval table on the iMac is
the judge for the rest. Assumed: the exponent is stable between two nearby readings (0.5-3), the bracket's ends are
never trusted (the margin jumps with layout), aim 1.05.

## Step 8, checked: the coarse table, the spread runs, and how far to trust GitHub times

Coarse tier on GitHub runners, model off (run 51130473433) against on (51130468550), same commit. Every case passes
both ways. Mass is the same or lighter in all but motor-mount (+0.5%): hook 36.7 to 30.0 g, upper arm 215.8 to 204.3 g,
arm link 53.3 to 52.7 g, bell crank 20.6 to 20.2 g. Only the wrist yoke changed method.
(2027-01-02: a 52.7 g arm link saved on 31 December bends 0.511 mm for 0.5 on the tetrahedral check, which was then
overruled by the voxel grid. Masses here show speed and repeatability, not that the lightest part passes.)

Runner noise: the turret (search mass identical to seven digits, so the same trajectory) read 915 s then 1033 s, the
wall bracket (same) 294 then 361 s, arm-link-driven (same mass and outcomes) 932 then 1237 s. A single GitHub time moves
13-30% with nothing changed, so a single time there is no speedup or slowdown: judge by outcome counts and stage times.

The wrist yoke with the model on went to the constrained stage (1668 s against 579 s). The search's pick was 18.6 g at
margin 1.61 where the model-off run found 15.0 g at 0.0447 (margin jumps 0.95 to 1.61 across 0.0045 of fraction);
the pick's looser fit put stress utilization under the 0.20 cut, and the constrained stage then found 15.17 g. Spread
runs (starts 0.8x and 1.25x, model off then on): yoke 15.0 / 17.7 / 15.5 g against 15.2 / 17.7 / 15.7 g; upper arm
216 / 226 / 206 g against 204 / 226 / 207 g. Mass spread within noise (yoke massRange 0.18 against 0.17, upper arm
0.097 against 0.106). The yoke's base start again went to the constrained stage with the model on (1590 s against 356 s),
so that one repeats; the other starts do not. Not fixed: it is the method rule reacting to a looser pick, and the
constrained part it ran was no heavier.

Ladder start (a prior exponent 1.2 and a quarter-step floor for a first reading with margin of 4 or more, branch
claude/project-thread-g59taq, run 51158817524): it only acts when the first reading is far above target, so 11 of 14
coarse cases are unchanged. It cut the Voron umbilical ladder to 3 outcomes (0.3, 0.075, 0.02) where it took 5, but
the printed hook came out heavier (30.0 to 34.9 g, 10 outcomes) and the bell crank 20.2 to 20.8 g. Not merged.

## Step 9: the Dream Recorder enclosure (real designer exterior, 2.4M-triangle back shell), GitHub runner 4 cores 15 GB, 2026-12-23

Four causes, each found by stack dumps and triangle counts (`LOADPATH_DIAG=1`), not guessed:
1. `_fill_pinches` judged every single-contact trial on the whole part (read 4,170 s per fill); a trial now reads a box
   3 ball radii round the contact (identical output on a single-contact case). Mesh to verify per fill 4,170 s to ~600 s.
2. Putting the cut skin back unioned a second copy of it onto the part (near-coincident surfaces a rounding step apart
   make sliver triangles): 845k triangles became 1.96M and memory 15 GB, killed. Now `skin ^ keep-outs` first: 843,708.
3. The builder decimated the cut skin, which left 288 open edges round the grille openings; it now decimates the sealed
   skin first, then cuts.
4. The five grille cutters (marching cubes of the void) were inside-out (volume -457 ... -90 mm3), and a boolean read
   the complement: "mesh is not a valid manifold" at their rims. `MeshShape` now orients any closed mesh outward.

Result (run 51456981560, 60 min cap): every outcome one body and valid, ladder 0.3 / 0.15 / 0.075 = 419 / 364 / 332 g,
SF 17.2 / 15.5 / 8.0; constrained 309 g SF 3.37 (t 1,880 s), 301 g SF 3.53 (t 2,618 s), 291 g SF 0.91 fails (t 3,287 s).
Before: three fills, none verified, SF 0.0. Part after skin step 159k triangles in the delivered path; peak RSS 10.4 GB.
Open: the all-balls neck candidate in the first pinch round still reads a whole 2M-triangle mesh.

## Step 10: the agent-mcp tutorial, quick mode (issue #130), 4-core 2.1 GHz cloud box, 2026-12-31

48 min (2853 s) on a CI runner. Three causes, found from py-spy samples and the jobs' progress.jsonl:
1. The tutorials job installed no PARDISO (the READMEs tell a reader to install `fast`), so every check ran AMG-CG and
   SuperLU. The first check of the solid block 68 -> 28 s, its SF 23.110584 both ways; the tutorial 1026 s here,
   every expect.json bound met unchanged.
2. A check with a memo (rings, seats) on an assembled grid past `direct.large_dofs()` (300k) and under the
   multigrid's 100k cells was not given `direct.verify_dofs()`, so each ring patch was a CG of its own: the 94,519-cell
   confirm 117 s alone -> 39 s with two tutorials running beside it, SF 9.9135 and 9.9128. Full runs take this path too.
3. The print-tolerance reading (tets on the thinned part) ran after a voxel confirm, where it has no tetrahedral reading to
   compare with: 113 s of the second job for a ratio of two methods. It now needs a tet confirm, as its schema says.

All three: 755 s (12.6 min) on this box, the delivered part the same as with the first alone (31.94 g, SF 9.9135).

## Candidate screen on the driven arm, #158 (2026-12-31)

At 72c01e96 on four Xeon 8573C cores, 16 GiB, Python 3.12 with crosscheck,
`python -m loadpath.evals.run arm-link --jobs 1` passed at the first fraction
(0.30, 54.246 g, confirmed SF 19.01, 307 s study, 318 s wall). There is no
bisection to remove. The same command for `arm-link-driven` passed in three
outcomes (45.384 g, SF 13.97, 2336 s study, 2345 s wall). The first outcome
took 168 s, the failing second 293 s more, the third another 283 s. The
first confirmation was logged at 837 s. The rest of the job is outside
that fraction search.

Replay the three fractions on a coarser design grid. Start cold, then
warm from the preceding density at beta 4. Use the study's filter radius
rule and iteration budget, reconstruct, and verify without local refinement
at the coarse pitch cap, retaining the original 3 mm contact band. Calibrate
each series by multiplying by fine/coarse margin at 0.30.

| Design pitch | Verify cell cap | Three probes, s | Margin at 0.30000 | At 0.19442 | At 0.21026 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.95 mm, original search | 60000 | 744 | 1.620 | 0.959 | 1.025 |
| 2.925 mm | 18000 | 120 | 1.620 | 0.644 | 0.774 |
| 3.90 mm | 7500 | 78 | 1.620 | 0.328 | 0.068 |

Both screens would reject the lightest passing design. At 3.90 mm the
order even reverses. Deflection at the last fraction was 10.616 mm
(2.925 mm grid, 0.595 mm), against 0.491 mm confirmed and a 0.5 mm limit.
These are probe times only. No screen was enabled or end-to-end saving measured.

An independent screen used the same 3.90 mm grid without reconstruction
or verification. Three SIMP solves took 51.63 s. Total compliances of
25422, 53777 and 205800 gave predicted margins of 1.620, 0.766 and 0.200
(first fine margin times first compliance divided by current compliance).
This also reversed the last two candidates.

### Branching from the higher fraction (#158)

At 48cbe31 the warm search seeds each lower fraction from the nearest
higher one. Repeat the probes above with 0.19442 and 0.21026 both
starting at beta 4 from 0.30, carrying its verified case weights
(`study._binding`). This isolates the warm branch. The full search also
tries a fresh layout on the first downward step.

| Pitch | Raw margins at 0.30, 0.19442, 0.21026 | Calibrated at 0.19442, 0.21026 | Three probes, s |
| --- | --- | --- | ---: |
| 2.925 mm | 1.760, 0.859, 1.074 | 0.790, 0.988 | 312 |
| 3.90 mm | 0.997, 0.174, 0.243 | 0.283, 0.395 | 236 |

Both grids recover the ordering. Scaling to the logged 1.620 anchor
still rejects the passing 0.21026 on both, even reversing the raw
decision at 2.925 mm. The two series ran concurrently with arm-link on
a shared four-core EPYC 9V74, 16 GiB. These timings include domain setup
and exclude confirmation. No candidate is discarded on this evidence.
The plain arm-link passed again in one outcome (54.246 g, SF 19.01,
0.484 mm, 533 s study, 617 s wall with the probes running alongside).

## Stall hunt over the shared set (2026-12-31, issue #132)

Tool: `python bench/stalls.py <case>` (seconds per stage, every solve, a flag on a solve over 100 s or 300 iterations);
the whole table: the `evals` workflow with `stalls` ticked. Box for the numbers here: 4-core, 15 GB cloud container.

| what stood still | before | after | same answer? |
| --- | --- | --- | --- |
| tool-grip base, first reconstruct: 135 load regions read the one skin 80 times | 907 s, unfinished | ~110 s | region distances bit for bit |
| the same reconstruct: the skin's distance grid built 5 times (alone) | 165 s, sweep beside it | 114 s | mesh vertices bit for bit |
| multigrid setup, padded node blocks, 15M entries | 24.7 s | 2.1 s | bit for bit |
| row sorts in the strength and mesh checks, 600k rows | 1.21 s | 0.08 s | bit for bit |
| wall-bracket-fasteners, final tet check, 1.79M dofs x 16 loads (one solve) | 138 s, 24 iterations | 59 s, 24 iterations | every mass and safety factor printed the same to 7 digits or more |
| large deflection on 20,898 dofs: SuperLU below 30,000, now PARDISO from 1,500 | 34.2 s | 13.0 s | tip displacement as printed |
| constrained search, a design whose limb hangs on the void: AMG-CG on the whole grid, 369k dofs x 3 cases (made from the wrist yoke) | 240 s, 400 iterations, then a factor | 13 s, factored at once | compliances as printed |
| arm-link-sandwich, the whole case: element matrices by einsum (20,000 cells 1.75 s, now 0.34) and the uncompiled lattice operator (2.7x) | 447 s | 227 s | mass and safety factor as printed; kernels to 1e-15 |

wall-bracket-fasteners as a whole, to its third tet verdict: 2,208 s before, 1,242 s after (tests of mine ran beside the
first ten minutes or so of the before run); solves over 100 s: 3 before, none after.

The whole set, GitHub hosted runner (4 vCPU, 16 GB), full tier, main at 5bb53e3c (so before the last three rows above),
run 52948862455. Stages are the three largest, wall seconds:

| case | wall s | result | stages, s | slowest solve |
| --- | ---: | --- | --- | --- |
| arm-link-cast | 357 | pass, 67.00 g, SF 22.21 | verify 136, optimize 98, tet check 45 | tet cg 1179960, 21it, 24 s |
| arm-link-driven | 491 | pass, 45.50 g, SF 14.37 | optimize 235, verify 179, reconstruct 55 | factor 621807, 0it, 26 s |
| arm-link-sandwich | 546 | pass, 41.89 g, SF 6.18 | other 443, verify 103 | factor 435933, 0it, 17 s |
| arm-link | 212 | pass, 54.25 g, SF 19.01 | tet check 60, verify 47, optimize 33 | tet cg 1009764, 19it, 20 s |
| bell-crank | 596 | pass, 21.86 g, SF 4.16 | verify 213, optimize (constrained) 114, optimize 74 | mg 192687, 9it, 8 s |
| enclosure-band-pod | 359 | pass, 3.73 g | optimize (switch) 245, enclosure (rest) 23, reconstruct 19 | - |
| enclosure-desk-hub | 1130 | FAIL, out of memory | optimize 388, reconstruct 233, verify 203 | factor 385179, 0it, 12 s |
| enclosure-remote | 1725 | FAIL, 39.85 g | optimize 652, reconstruct 618, verify 351 | factor 444558, 0it, 11 s |
| enclosure-smart-button | 338 | pass, 6.07 g | verify 81, optimize (switch) 45, check (switch) 45 | mg 1570647, 37it, 28 s |
| enclosure-speaker | 941 | FAIL, out of memory | assembly paths 267, enclosure (rest) 229, optimize (switch) 158 | - |
| enclosure-tool-grip | 123 | FAIL, 0.00 g | split 43, enclosure (rest) 22, domain 18 | - |
| intercooler-pod-core | 218 | pass | heat exchanger 215 | - |
| lpbf-intercooler-core | 24 | pass | heat exchanger 22, other 2 | - |
| mbb-beam | 1156 | pass, 15.71 g, SF 1.62 | verify 686, optimize 202, reconstruct 137 | factor 581868, 0it, 47 s |
| motor-mount | 336 | pass, 27.23 g, SF 4.16 | verify 96, tet check 72, reconstruct 47 | tet cg 433929, 18it, 12 s |
| printed-hook | 1940 | pass, 32.92 g, SF 2.55 | verify 725, tet check 563, optimize 337 | tet cg 1895577, 18it, 41 s |
| robot-turret | 3395 | FAIL, out of memory | tet check 1153, verify 1113, optimize (constrained) 435 | tet cg 2305257, 22it, 98 s |
| robot-upper-arm-fine | 3985 | pass, 160.51 g, SF 6.66 | optimize 3089, tet check 443, verify 220 | tet cg 3683472, 22it, 195 s |
| robot-upper-arm | 511 | pass, 189.42 g, SF 9.39 | verify 230, optimize 103, tet check 80 | tet cg 2632596, 22it, 38 s |
| robot-wrist-link-mjf | 480 | pass, 35.65 g, SF 4.87 | verify 175, optimize 110, tet check 91 | tet cg 707157, 160it, 69 s |
| robot-wrist-yoke | 1716 | pass, 11.74 g, SF 2.32 | optimize (constrained) 781, reconstruct 338, verify 332 | cg 397404, 293it, 122 s |
| wall-bracket-fasteners | 2934 | pass, 32.15 g, SF 2.59 | tet check 1406, optimize (constrained) 678, verify 411 | tet cg 1789398, 23it, 54 s |
| wall-bracket | 1170 | pass, 29.16 g, SF 2.60 | verify 350, tet check 244, optimize (constrained) 218 | tet cg 1845552, 17it, 13 s |

- Every part that finished passes, as on 2026-12-28 (run 52334003320), and weighs within 3.2% of it. `baselines/full.json`
  is older than that: it has the MBB beam at 10.28 g, which 12-28 already read at 15.72.
- Solves over the limits: the wrist yoke's (122 s; fixed since, not re-run on GitHub: here the yoke takes another path and
  does not meet it); two tet solves of the fine upper arm at 3.1M and 3.7M dofs (165 and 195 s in 22-23 iterations, with
  the search's own solves running beside them; 2.4M dofs took 50 s with nothing beside it); two multigrid solves that ran
  past 300 iterations in 3 and 31 s before the run handed over to another solver.
- Not a stall by the limits, worth a look: the MJF wrist link's tet solve takes 160 iterations where the others take 16-26.
- Speaker and desk hub outgrow 16 GB, and so did the turret in its constrained stage (#131 has the memory). Tool grip and
  remote stop at a load that touches no material, not at a solver. touch-mic-pad and touch-mic-feel were skipped there.
- The two public truth cases (4-core cloud box): so101-under-arm 251 s, synthetic-mouse 51 s, both pass, no stall.

Tried and left out: a block CG for the 16 columns (20 iterations for 21); the coarse factor in single precision (a
200:6:3 bar: 54 iterations for 17); what the coarse solve leaves taken in single (a 1000:2:1 bar: 52 for 32).

## Step 11: the check of every outcome (issue #184), 4-core cloud box, PARDISO, 2026-12-31

Verify runs on every outcome and every rounding trial. 20 checks of nine shared parts, taken from real runs and replayed
warm on an idle box, main at e11bf66a against 0bcd7a9d: 267 s -> 158 s (3.0-34.8 s a check -> 2.5-23.3 s).

| Part (checks) | Before, s | After, s |
| --- | ---: | ---: |
| arm link (3) | 62.3 | 37.7 |
| bell crank (3) | 17.0 | 11.3 |
| MBB beam (3) | 28.7 | 17.3 |
| motor mount (2) | 18.9 | 10.3 |
| printed hook (2) | 13.3 | 7.8 |
| robot turret (2) | 45.1 | 29.6 |
| wrist yoke (2) | 18.7 | 8.3 |
| MJF wrist link, pin-held (1) | 34.8 | 18.6 |
| wall bracket on screws (2) | 28.6 | 17.2 |

Every number in every report is equal to 1e-9 relative or, where it is a reaction that balances to zero, 1e-6 N or N mm.

1. The buckling check on cut cells (b432039e) had become 85-93% of a check. Its geometric stiffness and cell crossings are
   compiled (`cutops.py`; `LOADPATH_CUTOPS=numpy` for the old path): 9.4 -> 0.8 s on the arm link.
2. The hotspot boxes queue for PARDISO's one thread, one factor for one right-hand side each. They are factored in single
   precision and refined to double, and ordered by nodes: 1.19 -> 0.67 s for 56k dofs.
3. Cells cut alike (half to two thirds of them) have their matrices made once, without three-operand einsums: 4-10x.

Looked at and left: boxes on several one-threaded PARDISOs at once (6 boxes 8.3 -> 6.4-7.4 s before 2., more memory);
PARDISO's block storage (numeric phase 1.6x slower); stopping a rounding trial (`study._round_hotspots`) on the global
grid's reading, before its boxes: 14 of 20 trials were kept, and 3 of the 6 rejected could have stopped there.
