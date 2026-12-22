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

## Baseline (2026-12-14, main ae9b7db + this suite)

| case | s | to truth rms (input) | p99 | faces | Class-A |
|---|---|---|---|---|---|
| synthetic-mouse | 26 | 0.128 (0.376) | 0.40 | 38 | no, 1 wiggle |
| so101-under-arm | 151 | 0.593 (0.423) | 2.33 | 236 | no, 46 wiggle |
| flipper-one | 527 | 1.502 (0.925) | 4.97 | 738 | no, 202 wiggle |

The first real part fails the gate: on the SO-ARM101 under arm, which has holes and a lugged profile, the
surfacing ends farther from the STEP than the lumpy mesh it was given (0.59 against 0.42 mm RMS, p99 2.3 mm).
The mouse, a smooth freeform skin, improves threefold. This is the gap the suite exists to show. The Flipper One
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
