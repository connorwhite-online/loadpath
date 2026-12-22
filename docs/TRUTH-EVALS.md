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
`/mnt/project-files/eval-sourcing/SHORTLIST.md`.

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
3. Put the mesh and the 4 views in `/mnt/project-files/resurface/tripo/<source-id>/` (or any folder).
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

## Strength cases on imported CAD (`"import"` in a case)

A case with an `import` block runs `loadpath.cadimport` on the pinned part (design space = the part as drawn), takes
the supports and loads written in the case, runs the study and checks `expect`. The case's `physics` text says
where every load came from; no load is a round placeholder. First case: `so-arm-base-mount-stall` (shoulder servo
stall torque over the measured lever). **Its first run is not recorded yet**: on the 4-core cloud box the solid-part
verify took 70 s at 5.9k cells and the whole `--tier fast` run had not finished after 35 minutes, so treat it as a
performance target, not a pass/fail result, until a run is logged here.

`voron-umbilical-mount-chain` (Voron Trident cable mount, 3.0 N from an assumed 0.15 kg bundle at 10 m/s^2 plus
gravity): first recorded run 2026-12-22 (coarse tier, 4-core cloud box, log and row in `/mnt/project-files/truth-runs/`): PASS in 1424 s, safety factor 7.33 (goal 2.0), buckling 53, mass 1.26 g (-93.6% of the part), 2.4% volume fraction, min member 1.09 mm. The optimizer itself took 1.0 s of those 1424 s: about 215 s before the first optimize line, an `outcome` stage from 582 s to 1398 s, and a tet confirm 990-1329 s. A first attempt stopped at 15 min had no result because the stage log did not exist yet. The part is
22 x 37 x 77 mm. The first attempt failed at once because `cadimport` wrote a non-watertight keep for bolts a
washer-diameter apart; fixed in the same commit (`test_washers_on_tangent_bolts_leave_a_closed_keep`). The Voron PSU mount
(STL) and the Duck stand have no case: their loads (PSU mass, duck mass) are not stated in the repos, so a number
would be a guess. Add them when a mass is sourced.

`duck-stand-robot-weight` (Open Duck Mini stand, 7.85 N = an ASSUMED 0.8 kg robot built up from its servos, printed shell, 2S pack and Pi Zero 2W, since no repo states a mass) is blocked, not run: `cadimport` writes non-watertight keep meshes for the base bolt faces (149 bad edges, sliver faces where bore ends meet the z=-206 plane; both STL and OBJ fail to close them), so the study cannot load. It is registered with no tier so it is skipped until that is fixed; the next step is a watertight repair of the kept ring (or a slab built without coincident planes). The Voron PSU mount has one interface only, so no load can be placed on it; the Mean Well UHP-200R-24 weighs 468 g (RS listing; the plain UHP-200-24 was not found), so a PSU case needs a second preserved region first. The NIST parts are GD&T test pieces with no service load, so a load there would be invented.

## Import table (does `loadpath import` draft a sound study?)

`python -m loadpath.evals.truth.importcheck` runs `cadimport.import_part` on every pinned source with its suggested setup and checks that every mesh the draft writes is closed once welded (as the solver reads it). 2026-12-22, cloud box, main 40f4832:

| source | interfaces | keeps closed | s | notes |
|---|---|---|---|---|
| so101-under-arm | 0 | yes | 2.0 |  |
| so101-upper-arm | 0 | yes | 1.0 |  |
| so101-base | 0 | yes | 1.6 |  |
| so101-wrist-roll-pitch | 1 | yes | 3.6 |  |
| so101-rotation-pitch | 2 | yes | 1.0 |  |
| flipper-one | 10 | NO | 22.7 | flipper-one-bore-16-keep.stl, flipper-one-bore-5-keep.stl, flipper-one-bore-8-pattern-keep.stl, flipper-one-design-space.stl, flipper-one-face-0-mount-keep.stl |
| voron-stealthburner | None | ERROR | 518.9 | ValueError: mesh is not a valid manifold (Error.NotManifold) |
| flipper-zero-body | 0 | yes | 4.0 |  |
| voron-trident-umbilical-front | 2 | yes | 0.3 |  |
| voron-uhp-mount | 1 | yes | 0.2 |  |
| voron-sb-rapido | 5 | NO | 4.9 | voron-sb-rapido-bore-0-pattern-keep.stl, voron-sb-rapido-bore-6-pattern-keep.stl, voron-sb-rapido-bore-8-keep.stl, voron-sb-rapido-design-space.stl |
| duck-stand | 8 | NO | 1.6 | duck-stand-bore-16-pattern-keep.stl, duck-stand-face-7-mount-keep.stl, duck-stand-face-8-mount-keep.stl |
| so-arm-4040-base-mount | 2 | yes | 0.8 |  |
| nist-ctc-01 | 10 | yes | 1.8 |  |
| nist-ctc-04 | 43 | NO | 4.1 | nist-ctc-04-design-space.stl |
| nist-ftc-08 | 3 | yes | 2.3 |  |
| ploopy-mouse | 10 | NO | 332.9 | ploopy-mouse-bore-0-pattern-keep.stl, ploopy-mouse-bore-15-pattern-keep.stl, ploopy-mouse-bore-19-pattern-keep.stl, ploopy-mouse-design-space.stl |

Reading: single-solid parts with clean tessellation import cleanly (SO-ARM101 links, Voron Trident mount, Flipper Zero body, SO-ARM base mount, NIST CTC-01 and FTC-08). The failures are Flipper One, Voron Stealthburner printhead (3 solids), the Open Duck Mini stand (10), the Ploopy mouse (10), NIST CTC-04, and the full Stealthburner assembly (1.4M triangles, not a valid manifold, 519 s to fail). Two different causes so far, both in the source mesh rather than the rings:

- **Gaps in the tessellation (NIST CTC-04, a single solid):** `_tessellate` leaves 264 boundary edges and `heal_mesh` closes only part of them (88 loops left, widest gap 2.9 mm), so even the design space is open. Zero-area triangles (264) are dropped already; the gaps are faces whose meshes do not share nodes along a common edge.
- **Touching bodies (Duck stand, mouse):** the keeps carry zero-thickness folds (two coplanar faces back to back, e.g. at z = -199.99 around each 2.25 mm washer ring on the duck stand). Fusing the solids in OpenCascade first (BRepAlgoAPI_Fuse + UnifySameDomain) closed the duck's design space but not its keeps; not shipped.

Tried and reverted, none closed the duck keeps: capping washer rings clear of part planes, unioning bodies for the ring cut only, collapsing short edges with manifold's `simplify`, OBJ instead of STL, OCC fuse before tessellation. Next: find the specific coplanar pair behind the fold (it sits where a ring cap meets a nut-trap ceiling the feature finder does not model), and fix `_tessellate`'s unshared edges by meshing the sewn shell with one edge discretisation.

## Loaded-case first results (coarse tier, 4-core 16 GB cloud box, 2026-12-22)

Cases with an `import` block; logs and rows in `/mnt/project-files/truth-runs/`. One case at a time: two at once ran the box out of memory and killed a worker.

| case | load and source | result | s |
|---|---|---|---|
| voron-umbilical-mount-chain | 3.0 N, assumed 0.15 kg bundle at 10 m/s^2 + g | pass, SF 7.33, 1.26 g (-93.6%) | 1424 |
| so101-rotation-pitch-stall | 75.2 N = STS3215 stall 2.94 N.m over the 39.09 mm lever | FAIL: SF 1.42 at full solid (75.9 g), goal 2.0; the part as drawn cannot carry stall in PLA through its two 1 mm bolts | 68 |
| voron-uhp-mount-psu-weight | 2.30 N = half of 0.468 kg x g (UHP-200R-24 listing) at the far end | stopped at the 1700 s limit in its `method` stage; on the way SF 6.34 at 1.70 g (27% fill); SF read 0.0 at 30-65% fill before that, a connectivity failure worth a look | 1700+ |
| so-arm-base-mount-stall | 109.5 N = stall torque over the 26.86 mm lever | no clean result: killed by out-of-memory at 2346 s; the search had settled near 7.9 g (20% fill) at SF 2.0 | 2346 |
| so101-wrist-roll-pitch-stall | 37.7 N = stall torque over the lever to the farthest vertex, as a tip load | crashed twice in the eval row builder after 418-471 s (`KeyError: massReduction`, then `max() of an empty list`): the best outcome has no solved load case, probably because the 6 mm tip box at the farthest corner holds too little material. Now reported as an error, not a crash. Needs a load patch placed on material (e.g. the nearest cells of the design space) | 418 |

`tip` loads (voron-uhp, wrist roll/pitch) are placed by the runner: the load lands on the design-space vertex farthest from the support face and acts along the part's thinnest axis, F = T / lever.
