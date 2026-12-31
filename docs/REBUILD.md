# Rebuild: change one input, keep the rest (design, partly built)

Status: partly built. The verb is now `loadpath edit` / MCP `loadpath_edit` (`rebuild` / `loadpath_rebuild` are
deprecated aliases; `edit` also takes surface `--handles`, docs/SURFACE-EDIT.md). On main: with the noop and keep tiers and a cold
fallback (rebuild.py), the step tier from the CLI and the MCP tool (3.1 tier 2, below), study diff (studydiff.py), geometry diff by
named region (geomdiff.py), the warm tier from the CLI (3.3, warmmap.py) with the design-code check of 3.4
(`domain.designCode` in report.json), from the MCP tool too (rebuild.job_seed). Not built: the stationarity test of 3.4,
stage records and the read trace (2), the bench script.

Step as built: `loadpath run` of the edited study with `LOADPATH_REBUILD_SEED` naming a seed file (rebuild.Seed), on
the previous pick's grid only. The search (study._search) takes the previous part as one end of its bracket (its
fraction, and the margin the keep check read under the edited study), starts at the fraction that margin points at by
the previous run's own log-log margin-fraction slope, warm from the previous design (`x` in OUT/*.field.npz, stored
from now on; the densities for an older OUT), and from there runs as it always does: same steps, same stops, same
confirm. It keeps the build direction, the supports decision and the method the previous run settled. It applies when
every load is scaled by one factor or the edit does not reach the domain; else cold.

Measured (quick mode, cloud box, 4 cores, one run each; cold = `--policy cold` from the same previous run; IoU by
geomdiff against the previous part):

| Edit | Rebuild | s | g | margin | IoU | Cold s | g | margin | IoU |
|---|---|---|---|---|---|---|---|---|---|
| bell-crank load x1.4 | keep | 7.3 | 24.6 | | 1 | 318 | | | |
| bell-crank load x1.8 (old part 0.835) | step | 54 | 26.6 | 1.19 | 0.88 | 332 | 34.1 | 1.85 | 0.70 |
| that part, load 900 -> 600 N (old part 1.89) | step | 68 | 23.6 | 1.16 | 0.88 | 291 | 24.6 | 1.23 | 0.88 |
| wall-bracket load x1.53 (old part 1.74) | step tried, kept | 47 | 43.1 | 1.74 | 1 | 214 | 43.1 | 1.36 | 1.00 |
| wall-bracket load x2.2 (old part 1.21) | step tried, kept | 47 | 43.1 | 1.21 | 1 | 268 | 46.3 | 1.24 | 0.93 |

What the table does not show: the step stops by the search's rules, which is not always inside [1, 1.12) (1.19 and
1.16 above: the bracket closed to 10%, and a next step under 0.005). On the wall bracket the step found lighter parts
that passed the analysis grid (41.7 g, 42.1 g) and did not deliver them: quick mode has no confirm runs, the lighter
pick below each failed its one confirm, and an unconfirmed part is not delivered, so the previous part was kept. The
keep check (verify_under) read the wall bracket's previous part 25% stronger than the run did (1.21 against 0.97 at
x2.2). Cause, measured: it read the part as `loadpath verify` does, with no build direction (so no layer-bond limit,
which governs this part) and one read at the design grid's analysis cell (1.96 mm; the run's confirm reads at 1.20 mm).
It now reads as the run does: the previous run's grid and build direction (rebuild.carried_study, shared with
run_study's step), the search's read, then the finer confirm read. Quick, x1: 2.1338 against the run's own 2.1341; x2.2:
0.970, a fail, so it steps (from the MCP tool: 17 s to 46.4 g at margin 1.19; cold 268 s). The MCP step is a job of its
own, so when nothing lighter passes it does not fall back to the previous part by itself (the tool's answer `step.previousPart`
and `keepMargin` say which to deliver). Without the build direction and method carried over the
bell-crank step took 181 s: 27 s choosing a direction, 27 s on the constrained probe, 92 s settling supports.
Warm as built (warmmap.py, rebuild._warm): the edit moved the domain, so the step does not apply. The seed file
carries the previous design with its grid (origin, dims, active cells, preserved and support/load-touching flags; the
previous study's own grid is rebuilt when the field has none). Seed.open maps it onto the new domain: resample (linear,
weighted by the old active cells), reset to the uniform fraction within one feature size of every patch of cells whose
preserve / active / support-or-load masks differ (feature size = diameter of the largest ball inside the patch, so a
long bar moved sideways resets across its width, not its length), pin new preserved cells, scale the free cells to the
fraction, and refuse the start (cold) when the kept layout plus the reset cells leave a load on a piece no support
holds (`loose_loads`). When the new grid is offset from the old by part of a cell, a difference one cell
thick is the grid's own and is dropped (an opening by one cell). The run starts at the previous fraction (the part's
margin under the moved study is not a reading of the old part), no bracket, then the search's own rules. Cold instead:
design code, symmetry, process family or method differ; the map is refused; the pick is the search's solid
bound or does not pass.

Changed 2026-12-31 (#134), because most moved features still ran cold, or worse kept the old part:

- **The previous part with the edit drawn in is read first** (`warmmap.Mapped.carried`, `rebuild.Seed.carried`): its finished
  field on the new cells, solid where the edit preserves, its old hole plugged, no optimizing. When it passes, it is the part to beat, so an
  update is not delivered heavier than the old part needed to be; when it fails it is dropped without moving the search's
  bracket, since it is weak where the edit cut it. The so-arm base mount with its hole moved (quick) came back at 24.3 g
  before and at 10.5 g now, in 48 s; its first design, 10.5 g, took 43 min.
  When it holds over 10% more material than the previous part did (a moved hole leaves its old boss behind), it is only
  a fallback: the search runs from it and the lighter part is delivered. voron-uhp-mount at full resolution, move-hole:
  0.63 g at SF 2.10 in 2 min, where stopping at that part gave 0.86 g and a fresh run 0.66 g.
- **Kept only if it fits.** Before the strength read, the previous part is laid on the edited study's keep-outs, design
  space and preserved geometry (`rebuild.misfit`, 1 mm3 beyond what it already missed). Before, a part with its hole in
  the old place was kept when its margin was in the band. An edit the keep check does not read (milling, say) no longer
  keeps the part either.
- **Constrained picks start warm**: from the previous design at the previous limit and buckling scales
  (`limitScale`, `bucklingScale`, stored since). They were refused.
- **Supports or self-supporting carries** for a named build direction too; it was settled again on every run.
- **Same volume, not same fraction** when the design space grows or shrinks. Added room resets only itself.
- **The map is refused only when a load or drawn contact stands on no piece that a support holds.** Asking for all of them
  on one piece refused designs that rightly stand on two, and thin ones once scaled under half density.
- **A new material or load case** (no geometry moved) starts warm at the fraction the kept part's own margin points at.
- **MCP starts warm** (`rebuild.job_seed`); before, a moved feature always ran cold there. `--policy warm` is on the CLI.
- **Replaced files count as changes**: a run stores the hash of every file it reads (OUT/inputs.json), so a mesh changed
  under the same name is no longer "no input changed".

Measured, warm (quick, 4 cores, one run each; `loadpath rebuild` of the bell-crank base run, 271 s, 24.6 g; the move
is the a-boss and a-pin together along x; seconds include the keep check, 15-20 s; cold = the edited study run from
scratch; IoU against the previous part):

| Edit | Tier | s | g | margin | IoU | Cold s | g | margin | IoU |
|---|---|---|---|---|---|---|---|---|---|
| bell-crank a-pin and boss moved -8 mm (its radius) | warm | 84 | 23.8 | 1.53 | 0.64 | 209 | 24.1 | 1.77 | 0.50 |
| bell-crank a-pin and boss moved -16 mm (2x) | warm | 119 | 24.3 | 1.36 | 0.53 | 253 | 26.7 | 3.00 | 0.37 |
| wall-bracket top screw, boss and head moved -6 mm (before the confirm fix: warm refused after its run, cold) | cold | 334 | 44.3 | 1.72 | 0.85 | 179 | 44.3 | 1.72 | |
| the same, after the fix (a slower machine: bell-crank base 375 s, cold 344 s) | warm | 87 | 44.6 | 1.30 | | 344 | 44.3 | 1.72 | 0.85 |
| bell-crank -8 / -16 mm, same slower machine | warm | 130 / 193 | 23.8 / 24.3 | 1.53 / 1.36 | 0.64 / 0.53 | | | | |

The wall bracket first fell back to cold. The warm run's first part (the previous fraction, 44.6 g, margin 1.81)
passed the analysis read, a lighter one failed its one finer-grid confirm, and quick mode has no confirm runs, so the
heavier part that passed was never confirmed and nothing was delivered: rebuild paid both, 334 s against 179 s. The
search now confirms the next part that passed (study._confirm_next: lightest first, each once; a part the confirm
does not pass is never delivered), and warm delivers 44.6 g at confirmed margin 1.30 (analysis read 1.81). The
cold run's part is the same mass. On the bell crank the cold quick search takes three outcomes from 25% and stops at
6.25% with margin 1.8-3.0, so part of warm's mass edge there is the search ending nearer the band, not the map. An
earlier version took the longest side of a patch as its size: it reset 100% of the wall bracket (the head keep-out is
a 115 mm bar) and the run ended on the search's solid bound (396 g, margin 54), which rebuild now refuses to deliver;
the same version read 68 s / 23.2 g and 100 s / 21.1 g on the bell crank, a lighter result than the size used now.
Not tuned toward either number.

Measured after the changes of 2026-12-31 (`evals/survive` studies, quick, 2 pinned cores each, one run each; warm includes
the fit check):

| Edit | Tier | s | g | margin | Cold s | g | margin |
|---|---|---|---|---|---|---|---|
| shelf bracket, screws M5 to M6 | warm | 85 | 24.7 | 1.09 | 635 | 33.5 | 3.85 |
| shelf bracket, one screw moved | warm | 65 | 33.8 | 1.77 | 170 | 26.2 | 1.01 |
| belt tensioner, idler at 70 mm | warm | 151 | 6.4 | 1.22 | 292 | 7.6 | 5.15 |

The mass scatters both ways at quick's 30 iterations: on the moved screw the warm run's fourth and last try was 25.7 g at
margin 0.98, a miss by 2%, so its first part (33.8 g) was delivered.

The change benchmark on two of its parts (`python -m loadpath.evals.changes.run PART --arms loadpath,loadpath-cold`, 71a57e7,
quick, 2 pinned cores, one run each; every part passes the separate validator, every rebuild was warm):

| Part | Change | Warm min | g | SF | Cold min | g | SF |
|---|---|---|---|---|---|---|---|
| voron-uhp-mount-psu-weight | move-hole | 2.5 | 0.71 | 2.7 | 7.0 | 0.67 | 2.0 |
| voron-uhp-mount-psu-weight | stretch-10 | 2.1 | 0.70 | 2.2 | 5.4 | 0.71 | 2.1 |
| voron-uhp-mount-psu-weight | material-abs | 1.9 | 0.57 | 2.2 | 6.9 | 0.65 | 3.6 |
| voron-uhp-mount-psu-weight | load-side | 2.5 | 0.70 | 2.6 | 7.6 | 0.72 | 3.2 |
| voron-umbilical-mount-chain | move-hole | 1.9 | 1.13 | 3.6 | 6.1 | 2.32 | 46.1 |
| voron-umbilical-mount-chain | stretch-10 | 1.8 | 1.08 | 3.9 | 9.9 | 1.62 | 2.1 |
| voron-umbilical-mount-chain | material-abs | 3.1 | 1.13 | 8.2 | 6.2 | 2.01 | 51.3 |
| voron-umbilical-mount-chain | load-side | 4.3 | 1.97 | 2.9 | 11.9 | 1.95 | 2.2 |

Median 2.3 min warm against 7.0 cold; 2.0 to 5.4 times faster change by change, 3.0 at the median. Mass is within 6% of
cold on four of the eight, at the most 6% heavier, and 12 to 51% lighter elsewhere, because quick's cold ladder stops after three parts with margin
left and the warm search starts below it. At full resolution that gap is gone.

The same at full resolution (`--full`, 73d2f34, 2026-12-31, one run each on 4 cores; voron-uhp-mount on a cloud box,
voron-umbilical on a GitHub runner; every rebuild was warm). SF is the run's own, confirmed on tets; in brackets the benchmark's
validator on voxels, the lower of 120k and 200k cells:

| Part | Change | Warm min | g | SF | Cold min | g | SF |
|---|---|---|---|---|---|---|---|
| voron-uhp-mount-psu-weight | move-hole | 1.4 | 0.64 | 2.21 (2.10) | 6.4 | 0.67 | 2.95 (2.66) |
| voron-uhp-mount-psu-weight | stretch-10 | 3.9 | 0.65 | 2.24 (2.21) | 6.2 | 0.65 | 2.11 (1.90) |
| voron-uhp-mount-psu-weight | material-abs | 3.8 | 0.59 | 2.35 (2.16) | 3.6 | 0.58 | 3.34 (2.91) |
| voron-uhp-mount-psu-weight | load-side | 1.7 | 0.68 | 2.22 (2.10) | 5.9 | 0.71 | 2.61 (2.10) |
| voron-umbilical-mount-chain | move-hole | 1.3 | 1.08 | 6.54 (7.84) | 5.6 | 1.09 | 6.85 (7.39) |
| voron-umbilical-mount-chain | stretch-10 | 1.6 | 1.12 | 7.60 (6.00) | 8.9 | 1.12 | 7.60 (6.00) |
| voron-umbilical-mount-chain | material-abs | 1.3 | 0.94 | 7.05 (9.06) | 3.2 | no part | |
| voron-umbilical-mount-chain | load-side | 5.5 | 1.51 | 2.10 (1.94) | 12.2 | 1.53 | 2.49 (2.16) |

Before 73d2f34 four of the eight warm parts read 2 to 16% under 2.0 on the validator, because a pick was accepted on one mesh with
its reading still moving. The final check now refines a near-target pass until what is left to move cannot turn it into a fail: one
warm part is 3% under (umbilical load-side), and one cold one 5% (uhp stretch-10; finer tets read it 2.11 at 0.4 mm and 2.13 at
0.35). It adds up to 1.6 min to a warm rebuild that ends near its target (uhp material-abs 2.2 to 3.8), and nothing beyond the
spread between runs where the pass is clear.

The cold run without a part read a candidate as loose on 1.0 mm tets (0.0096 of the goal), which ended its search. The likely cause, seen on a
sound one-piece uhp candidate, is the mesh parting at a neck its lattice is too coarse for; such a part is now read at the first
finer size where the mesh is whole (crosscheck._whole_size, aedb164). The same run with that change, on a cloud box, delivered 0.94 g
at 7.58 in 14 min; its first reading was not loose there, so it does not prove the cause.

`load-x2` was not run. `amazinghand-proximal-stall` cannot price a warm start: its baseline run finds no part that passes. The robot-arm parts at full resolution are not measured here (#133).

Sections 2-6 below are the design; speed numbers there are predictions until the bench script (bench/rebuild.py, section 6, not written) measures them. Line numbers are of 2026-12-12.

An agent edits one input of a study that already ran (a load, a hole position, the material, the exterior) and gets
back a part that passes the same validator, stays as close to the previous part as the physics allows, and a diff
that says what changed and why.

## 1. What exists, and what it does not cover

`checkpoint.py` replays optimizer calls only; `recall.py` replays and rescales only for an identical normalized load
pattern and cell count, from a global store; `run_one` warm-starts within one search; `OUT/*.field.npz` holds `xphys`
and pitch but no grid and no design variables; nothing names what the optimizer grew. Mesh, verify, confirm, the tet
check, process checks and slice always run again.

The speed log's arm-link profile: optimizer 2%, `verify_part` 23%, tet check 22%, reconstruct 9%, about 6 outcomes
per search times 3 pitch starts per delivered part. So replaying optimizer calls is worth little. A rebuild is fast
when it **does not search again**: one candidate meshed and verified once, instead of about 18.

## 2. Dependency graph

### 2.1 How it is derived

Not from a hand-written table. Each stage gets a record `{stage, key, reads, seconds, artifact}` under
`OUT/rebuild/stages/`, and its key is built two ways:

- **Derived inputs by content.** Where a stage takes an artifact (the domain, a density field, a mesh, a report) the
  key hashes the artifact, as `checkpoint._feed` does today. This gives early cutoff: an edit that changes the study
  but leaves the domain's arrays equal reuses everything below the domain.
- **Study reads by trace.** Where a stage reads the study directly, it runs against a recording view of `Study` that
  notes each attribute path read (and each key of `study.raw`). The record stores the paths and a hash of their
  values. A stage is reusable when its artifact inputs hash the same and the new study has the same values at the
  recorded paths.

### 2.2 Predicted graph (from reading; the test in 2.3 decides)

| Stage | Reads | Code |
|---|---|---|
| domain | designSpace, preserve, keepOut, supports, loadCases, symmetry, pitch, maxElements, gravity, thermal, fasteners, stock, vibration, massProperties, aero, inertia masses; material E and density for impact cases and self-weight | `domain.build_domain` |
| optimize(vf) | domain; `study.elastic(design=True)`; minMember and minHole (filter radius); maxIterations; `_making` (print direction, extrusion, access, pattern, maxMember, drains, onePiece); goal (buckling, stiffness limits); **material.E** (`buckling_modulus`); the start design `x0`; `binding`, read from the previous outcome's verified report | `study._attempt` |
| mesh | field or level; domain; preserve, keepOut and designSpace shapes; minMember; process minimum wall | `reconstruct` |
| verify | mesh; supports, loadCases, material, goal, process, thermal, durability, fasteners, fits | `verify_part` |
| hotspot rounding | mesh, verify report | `_round_hotspots` |
| confirm | mesh; verify's inputs; **free memory** (`_confirm_cells`) | `_confirm` |
| tet check | mesh; verify's inputs | `tet_confirm` |
| process checks, slice, build sim, castability | delivered mesh; process, slicer, print direction, buildSim, foundry | `study.py` 1612-1850 |
| outputs (STL, 3MF, STEP, render, viewer, bundle) | mesh, report | `__main__.py` |

Predicted recomputation for single edits, as things are and as designed:

| Edit | Today (`run` again) | Rebuild |
|---|---|---|
| nothing | everything but optimizer calls | nothing; outputs byte-identical |
| material strength only | optimizer call 1 replays; later calls diverge through `binding` and the search path; all mesh and verify run | field and mesh reused; verify, confirm, tet run on the previous part; search only if its margin left the band (3.1) |
| material E (same nu) | every optimizer key misses, because `buckling_modulus=study.material.E` is in the options even when buckling is off | as strength, when buckling is off in the optimizer |
| all loads times k | every key misses (`domain.loads` is hashed as written) | as strength, when 3.2 allows |
| one load's size or direction | all miss | domain rebuilt (loads only); warm optimize; mesh on |
| hole or interface moved | all miss; pitch and origin may move too (`choose_pitch` samples occupancy) | domain; mapped warm optimize (3.3); mesh on |
| slicer or foundry option | all optimizer calls replay; mesh, verify, confirm, tet run again | that stage only |

### 2.3 How it is verified

tests/test_rebuild_graph.py (not written): a small study (a few thousand cells), one base run, then one rebuild per row of a
mutation table (one study path each). For each rebuild the set of stages with `status: recomputed` in
`rebuild.json`, and `checkpoint.stats()`'s replayed and restored counts, must equal the set predicted from the base
run's recorded reads. A stage that recomputed without a changed read, or was reused with one, fails the test. The
no-op row must report zero recomputed stages and identical output hashes.

## 3. Warm-start policy

Rule: the previous delivered part is the first candidate, and the validator is never replaced by a prediction.
Whatever is delivered went through `verify_part`, `_confirm` and the tet check as a cold run's pick does, with the
new study. Rescaled readings are used to choose what to run, not as the delivered evidence.

### 3.1 Tiers, tried in order

1. **Keep.** Mesh reused, verified under the new study. If it passes and its margin is inside the band the search
   itself stops in (the bracket the search accepts; use the search's own stopping rule, not a new number), deliver
   the previous geometry unchanged. Volume added and removed are zero.
2. **Step.** It passes with more margin than the band, or fails: the design is still right, the amount of material
   is not. Next fraction from the margin-fraction slope the previous run's outcomes measured
   (`recall.first_fraction` does this log-log interpolation), warm from the previous design, as `run_one` already
   steps.
3. **Re-optimize warm, else cold (3.4).** The load pattern or the domain changed: start from the mapped previous design (3.3) at the
   previous part's material volume.

### 3.2 A load change through linearity

Compliance at a fixed fraction does not depend on the load's overall scale, E or strength (`recall.py` docstring),
so with all loads times k the previous field is the optimizer's answer still, and stress and deflection scale by k.
That holds only when nothing in the problem has its own scale. It does not hold, and the edit is treated as a
pattern change (tier 3), when the study has any of: self-weight, a thermal block, fastener preload, inertia relief,
impact cases (energy, not force), the buckling constraint on in the optimizer, FDM warp limits in the optimizer,
vibration constraints, push-only seats with a gap, or durability driving the margin (`_durability_drives`). This
list must be computed from the study by one function with a test per entry.

### 3.3 A moved hole, mapped to a start design

1. Build the new domain. Resample the previous design variables onto the new cell centres (linear, as
   `_coarse_start` does between grids). This needs the previous grid: store origin, dims, `elem_ijk` and `x` beside
   the field from now on.
2. Find the changed cells: where the old and new preserve, keep-out or design-space masks differ. Reset the design
   to the uniform fraction within one changed-feature size of them (the feature's own extent: Saint-Venant, the
   disturbance of a local change dies out over about its own size). Elsewhere the old layout stands.
3. Pin new preserved cells solid and new voids empty; scale the free cells to the target volume.
4. Check that every load and drawn contact stands on a piece that a support holds (`warmmap.loose_loads`; the
   design may stand on several). If not: cold. Then run at `_WARM_BETA`, as warm starts do.

### 3.4 When warm is unsafe

Go cold, and say so in the diff, when:

- the mapped start leaves a support or load on void (3.3 step 4), or the warm solve raises (the existing
  `RuntimeError` path);
- the warm result is malformed (`_malformed`) and `_cold_instead` prefers the cold one;
- the design code changed since PREV (hash of `recall._DESIGN_CODE`): checkpoints carry no code key, so a rebuild
  across versions would replay old results;
- the symmetry, the process family or the method changed (a new material in the same family starts warm);
- the previous design is far from stationary under the new loads. One solve of it under the new loads gives the
  optimizer's stationarity residual, to compare with the one it converged to. **Open:** the ratio at which warm
  stops paying is unknown and must be measured on the eval suite (not `evals/heldout`), not chosen.

A warm start biases the result to the previous local optimum. That is the point (stability) and it can cost mass.
`--compare-cold` runs the cold search too and reports both; section 6 measures how often cold is lighter and by how
much.

## 4. Stable names and the diff report

### 4.1 Names

Names come from the study's ids, never from mesh or body indices. (Today the bundle names an unnamed load by list
position, `ld.region or li + 1`, and `_nearest_region` skips regions with no id: `check` should ask for ids.)

- **Interfaces:** `preserve/<id>`, `support/<region>`, `load/<case>/<region>`, `keepOut/<id>`; the bundle already
  uses this form.
- **Catchments:** each solid cell belongs to the interface it is nearest to *through the solid* (geodesic distance
  in the part, not straight-line: a strut beside a boss but joined elsewhere is not that boss's). Region name:
  `near/<interface>`.
- **Members:** the band where two catchments meet: `span/<A>|<B>`, ids sorted. Several disjoint bands between the
  same pair are ordered by the force they carry in the governing case, `#1` the largest. Force per case is an
  attribute, not part of the name.
- **Study paths** in the diff address list items by id or name, not position: `loadCases[lift].loads[tip].force`.

Built for the exported solid (`loadpath/facenames.py`): with `run --step` each exact face is named
`preserve/<id>` or `keepOut/<id>` (a face on several: `preserve/<id>:wall`, `:top`...) in the STEP file's face names
and in `<part>.faces.json`; every other face is pooled as `near/<interface>` (nearest region, not geodesic). A region
drawn as a union names each of its shapes (`keepOut/screws[1]`), a face on the design space is `envelope:top`..., a region
a support or load names also answers to `support/<id>`, `load/<id>`, and a flat that lies in a wider face to its own name
(`preserve/shelf:top` -> `envelope:top`) (`aliases`). `loadpath faces-diff A B` and
`rebuild.json`'s `faces` say which survive. `near/` pools and the split of a region's wall are not stable.

Volume added is assigned by the new part's catchments, volume removed by the old part's, both sampled on one grid at
the finer of the two pitches.

### 4.2 `NEW/rebuild.json`
```json
{"previous": {"out": "PREV_OUT", "studySha256": "...", "code": "..."},
 "inputsChanged": [{"path": "loadCases[lift].loads[tip].force", "before": [0, 0, -400], "after": [0, 0, -600],
                    "kind": "loadScale|loadPattern|geometry|material|goal|process|output"}],
 "policy": {"tier": "keep|step|warm|cold", "why": "...", "coldBecause": null},
 "stages": [{"stage": "optimize", "key": "...", "status": "reused|recomputed|skipped",
             "seconds": 0.0, "secondsPrevious": 31.2, "because": ["loadCases[lift]..."]}],
 "seconds": {"rebuild": 0, "previousRun": 0},
 "mass": {"before": 0, "after": 0},
 "cases": [{"name": "lift", "safetyFactor": {"before": 0, "after": 0}, "deflection": {"before": 0, "after": 0},
            "peakAt": {"before": "'boss-a' (1.2 mm away)", "after": "..."}}],
 "geometry": {"volume": {"before": 0, "after": 0, "added": 0, "removed": 0}, "unchangedShare": 0.0,
              "regions": [{"name": "span/boss-a|mount", "added": 0, "removed": 0,
                           "status": "kept|grown|thinned|new|gone",
                           "why": "carries 84% of case lift, which rose 1.5x"}],
              "interfaces": [{"name": "preserve/boss-a", "moved": [5, 0, 0], "faceDeviation": 0.0}]},
 "validator": {"passes": true, "margin": 0, "confirm": {}, "tet": {}}, "warnings": []}
```

A region's `why` is built from measured things only (the change in the force it carries per case, and which changed
path reaches it). `faceDeviation` comes from `render_interfaces`-style checks on the delivered part.

### 4.3 Why each feature changed

`loadpath explain OLD_OUT NEW_OUT` (`--json`, `--no-analysis`), and `explained` in `rebuild.json`, list every feature that
differs and the check that fails without it (`loadpath/explaindiff.py`). Each change is taken back and the new study's
checks are read: a drawn shape against its own geometric check, a body zone that grew by analysing the new part without
the added material. The entry carries the check, its value without the feature, its value now, its limit, and the study
paths that changed and can reach it:

```
edited: loadCases[shelf].loads[0].force
grown    near/shelf 11720.0 mm3
         safetyFactor (shelf): 1.156 without it, 2.213 now, limit 2.0
grown    near/screws[1] 2794.0 mm3
         safetyFactor (shelf): 1.215 without it, 2.213 now, limit 2.0
grown    near/bosses[0] 88.28 mm3
         no check needs it
```

`required: false` means no check asks for the change: the search landed elsewhere, or (`thinned`) it saves mass.
`leaner` says what the part weighs with all of its growth taken back when it still holds the loads: the base mount of
`evals/changes` with its hole moved went from 10.5 to 24.3 g in quick mode, and none of the growth was needed.
Cost: two to `zones + 3` verifies; in a rebuild no new one starts once they have taken as long as the rebuild did, and
the zones left say `because: null`.

## 5. CLI and MCP
```
loadpath rebuild PREV_OUT study.json --out NEW
    [--set PATH=JSON ...]     # edit the previous study instead of giving a new file
    [--policy auto|keep|step|warm|cold] [--compare-cold] [--time-limit MIN] [--dry-run]
```

- `--dry-run` prints `inputsChanged`, the predicted stages and the tier; runs nothing.
- `NEW` must differ from `PREV_OUT`. Stage records and checkpoint calls are hard-linked from PREV, so PREV stays
  rebuildable and a chain of rebuilds works.
- `loadpath run` writes `OUT/study.json` (the resolved study) and the grid beside each field from now on. An older
  OUT: `--prev-study FILE`, tiers keep and cold only.

MCP, one tool, shaped like `loadpath_start`:
```
loadpath_rebuild(job_id: str, study: dict | str | None = None,
                 edits: list[{"path": str, "value": any}] | None = None,
                 base_dir=None, policy="auto", compare_cold=False, time_limit=None, dry_run=False) -> {"job_id", "parent", "predicted": {...}}
```

Give `study` or `edits`, not both. It takes a job id, not a folder: checkpoints are pickles, and loading one from a
folder someone else wrote runs their code. `loadpath_status` returns `rebuild.json` under `"rebuild"` and
before/after renders from one camera.

## 6. Benchmarks and what to claim

bench/rebuild.py (not written), on the eval suite's studies (never `evals/heldout`), results to `docs/development-notes/SPEED-LOG.md`. Per study:
a base run, then each edit as (a) a rebuild and (b) a cold `run` of the edited study, same box, same cell budgets.
Edits: none; safety factor target; strength; E; all loads times 1.5; one load turned 15 degrees; a hole moved by its
diameter; an exterior edit; a load case added.

Measured per pair: wall seconds; mass of rebuild against cold; pass under the same validator; volume changed against
the previous part for rebuild and for cold (the stability number: how much less a rebuild moves the part than a
fresh search does); observed stage set against predicted.

Against parametric CAD: the same bracket as a FreeCAD model (headless `FreeCADCmd`), the same edits, timing
recompute alone and recompute plus its FEM workbench's solve. Onshape only if someone has an account to time it
with; otherwise it is not in the table.

Can be claimed, once measured: "a rebuild is N times faster than running the edited study from scratch" per edit
class with the mass penalty beside it; "it changes X% of the part where a fresh search changes Y%"; "every rebuilt
part passed the same validator as a cold run".

Cannot be claimed:

- Faster than CAD regeneration. A feature tree recomputes a moved hole in well under a second; a rebuild that
  optimizes will not. Compare what each returns: CAD, the same shape with the hole moved and nothing about strength;
  rebuild, a re-sized, re-verified part and a diff.
- "100x" as one number. The no-op and keep tiers may reach it against a cold run; the warm tiers still pay one mesh,
  verify, confirm and tet check.
- That the rebuilt part is the lightest. It is the lightest near the previous design.

## 7. Open problems, hardest first

1. **Stability against optimality.** No principled threshold yet for "the old layout no longer suits" (3.4). Needs
   the eval measurement.
2. **Member names under topology change.** A strut that splits, or two that merge, has no single right name. When
   the catchment graph changes the diff should say `new` and `gone` rather than guess.
3. **Grid drift.** A geometry edit can move pitch and origin, so the mapped start is blurred and thin members can
   fall under a cell. Pinning the previous pitch and origin where the new bounds allow avoids it, weighed against
   `maxElements`.
4. **Recording reads without missing one.** The view must survive `dataclasses.replace` and treat
   `study.impact_scale` (written by `verify_part`) as state. A read through a closure or a copy that escapes the view
   reuses a stale result silently. The mutation test only covers the paths in its table.

## 8. Traps in the existing code (read, not reproduced)

- `checkpoint.start(out, resume=False)` deletes `OUT/checkpoint/calls`: `run` again into PREV_OUT destroys what a
  rebuild would reuse.
- Checkpoint keys hold `domain.loads` unscaled and `buckling_modulus` (E) always, so a load-scale or E edit misses
  every key though the designs would be identical.
- Later calls are keyed on `x0` and on `binding` (from the previous verified report): one changed result changes
  every key after it.
- `recall`'s geometry key (recall.py 139-157) leaves out the thermal block, seats, inserts, volume weights,
  vibration and impact data, and the goal: studies that differ only there share stored designs. Its rescaled confirm
  (`_rescaled`) guards durability and clearances only, so a replayed pick's confirm margin may not see buckling or
  thermal limits. Check before building on it.
- `_confirm_cells` follows free memory and the auto method's time box follows `r.seconds` (near zero for a replayed
  search), so one study can take another path on another machine or on replay. Pin the confirm cells; use the
  previous run's seconds.
