# Rebuild: change one input, keep the rest (design, not built yet)

Status: partly built. On main: `loadpath rebuild` / MCP `loadpath_rebuild` with the noop and keep tiers and a cold
fallback (rebuild.py), study diff (studydiff.py), geometry diff by named region (geomdiff.py). Not built: the step and
warm tiers (3.1-3.4), stage records and the read trace (2), the bench script. Measured so far (bell-crank, quick
mode, cloud box, one run each): load x1.4 kept in 7.3 s against a 318 s cold run, safety factor 4.432 -> 3.165
(= 4.432/1.4, linearity holds); load x1.8 fails the old part (margin 0.835), the cold fallback takes 332 s and
changes 30% of the volume (IoU 0.70), so the warm tier is what is missing there. Everything below is design; every speed number is a prediction until `bench/rebuild.py` (section
6) measures it. Written from reading the code on 2026-12-12; nothing was run. Line numbers are of that date.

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

`tests/test_rebuild_graph.py`: a small study (a few thousand cells), one base run, then one rebuild per row of a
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
4. Check that every load still reaches a support through the start design (`onepiece.split_supports`, as
   `_coarse_start` does). If not: cold. Then run at `_WARM_BETA`, as warm starts do.

### 3.4 When warm is unsafe

Go cold, and say so in the diff, when:

- the mapped start leaves a support or load on void (3.3 step 4), or the warm solve raises (the existing
  `RuntimeError` path);
- the warm result is malformed (`_malformed`) and `_cold_instead` prefers the cold one;
- the design code changed since PREV (hash of `recall._DESIGN_CODE`): checkpoints carry no code key, so a rebuild
  across versions would replay old results;
- the symmetry, the process family or the method changed;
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

## 5. CLI and MCP
```
loadpath rebuild PREV_OUT study.json --out NEW
    [--set PATH=JSON ...]     # edit the previous study instead of giving a new file
    [--policy auto|keep|warm|cold] [--compare-cold] [--time-limit MIN] [--dry-run]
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

`bench/rebuild.py`, on the eval suite's studies (never `evals/heldout`), results to `docs/SPEED-LOG.md`. Per study:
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
