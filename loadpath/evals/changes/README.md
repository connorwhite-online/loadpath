# Change benchmark

A requirement of a real part changes. Does a passing part come back, how long does it take, and how much memory? The
follow-up to `evals/survive` (three written-out briefs, agents only), made to be re-run by anyone without an agent.

```
pip install -e ".[render,crosscheck,step]"
python -m loadpath.evals.changes.run --list
python -m loadpath.evals.changes.run so-arm-base-mount-stall            # all changes, plain CAD against loadpath
python -m loadpath.evals.changes.run so-arm-base-mount-stall --changes move-hole --arms loadpath,loadpath-cold
python -m loadpath.evals.changes.run so101-under-arm-stall --repeat 3   # the spread from run to run
```

- **Parts**: the loaded cases of `evals/truth/manifest.json` and those in `cases.py`, pinned CAD with loads derived from
  physics. Two are held out (`HELD_OUT` in `cases.py`): run them with `--held-out` to report, never to shape a fix.
- **Changes** (`edits.py`): `load-x2`, `load-side`, `material-abs`, `move-hole`, `stretch-10`. Rules, not per-part
  definitions: a hole moves by its own diameter, the length grows 10%. A change a part cannot take says why (n/a).
- **Arms**: `cad-edit` is the designer's part with the same edit made in CAD and nothing resized, the floor a
  tool has to beat. `loadpath` rebuilds from its own baseline; `loadpath-cold` starts over, so the two together price a warm
  start. `cad-agent` and `loadpath-agent` put a signed-in agent on the prompts in `prompts.py`; `--prep` and `--score`
  do the same with an agent you drive yourself.
- **Verdict**: a separate process reads only `part.stl` and the changed study. A pass needs the whole safety factor; a
  part whose only fault is reaching 90 to 100% of it fails as a near miss, counted in its own column. An arm's own claim is shown when it
  disagrees, never used. Mass is reported, not judged: `cad-edit` usually passes when the designer left margin, so
  compare mass on the rows where both pass.
- **Repeats**: `--repeat N` makes every loadpath run N times, its baseline too, and shows least to most.
- **Full resolution**: `--full` takes hours a part. The `Change benchmark` workflow runs it on GitHub (queue first, see
  docs/SWARM.md).
- **Cost**: wall minutes and the largest resident memory summed over the arm's process tree. Run one part at a
  time on an idle box and quote the box. `DIR/results.md` is the table; finished rows are kept, `--redo ARM` repeats them.

What to distrust:

- The validator is loadpath's own `verify`, so it shares loadpath's modelling errors, for every arm. `evals/survive/independent.py`
  is a check by a second solver on one part.
- A strength reading moves with its grid. Ten parts from here on 40k, 80k, 120k and 200k cells (2026-12-31, after 5038cbe8): 40k,
  what the other evals use, was within 11% of 200k on nine of them and 24% high on the tenth; 120k was within 6% on eight,
  29% and 16% high on two (forearm load-x2: 1.91, 2.36, 2.55, 1.98). So a part must pass on 120k and on 200k cells, the
  lower reading is shown, and a part whose two differ by over 10% is noted as not settled. The run's own reading is shown
  beside it and never decides.
- The envelope is the original part, so loadpath can only remove material from it: no arm may grow a rib outside.
- `load-side` on a case loaded by a servo's torque turns that torque about another axis, which stands for a knock, not
  for something the servo can do.
- No part here is milled or cast: the validator would also need a limit on what the cutter cannot reach.
- `--quick` (the default) is loadpath's coarse grid. Compare quick with quick.
- These cases are in the open; do not tune the library to a row here, and never edit a change to get a pass.

## Reading (2026-12-31, made at f63ef9e4 with `--quick` on a GitHub runner, scored on 120k and 200k cells at d166230f, 2027-01-02)

Rebuild arm, target safety factor 2. Mass in g, lower safety factor of the two grids, minutes. Each was run twice: masses and safety
factors came out the same, minutes within 0.1.

| change | `so-arm-base-mount-stall` (PLA) | `so101-under-arm-stall` (PETG) |
|---|---|---|
| baseline | 10.5, 2.48, 19.1 min | 17.4, 4.13, 8.3 min |
| move-hole | 10.5, 2.29, 1.2 min | 14.2, 3.17, 4.0 min |
| stretch-10 | 11.7, 2.76, 5.4 min | 19.0, 3.69, 5.5 min |
| material-abs | 6.8, 2.01, 3.0 min | 11.9, 2.69, 4.6 min |
| load-side | **fails**: 10.5, 1.60, 0.3 min, not settled (2.18 on 120k) | 48.6, 4.19, 7.5 min |
| load-x2 | no part, and none fits the solid envelope | **near miss**: 19.6, 1.99, 4.1 min, not settled (2.43 on 120k) |

The designer's part with the same edit weighs 51 to 61 g (base mount) and 104 to 131 g (forearm).

- `load-side` on the base mount kept the old part: its own reading passed it.
- `syringepump-base-stall-metal` (AlSi10Mg, 1913813e, one run, scored before the last fix): 3 of 5 pass at 684 to 738 g against 814 to 872 g as drawn: move-hole
  2.14 in 5.1 min, stretch-10 2.29 in 14.3 min, load-side 2.15 with the part kept. load-x2 gave no part although the
  solid part passes at 2.54; in ABS even the solid part breaks. Peak memory 10.7 GB.
- `so101-rotation-pitch-stall` has no loadpath row: its baseline took the 16 GB runner down, most likely out of memory.
- The forearm is heavier than it needs to be: ABS, the weaker plastic, gives the lighter part, and `load-side` has twice the safety
  factor asked for.
- `amazinghand-proximal-stall` has no answer for four of its six studies: the designer's solid part reads 1.80 as drawn. No
  loadpath run delivered a part, including on the two studies the solid part passes.
- Rebuild from nothing (`loadpath-cold`, ed4524b5, base mount): 4 of 5 pass, 12 to 31 g, 16 to 28 min a change.
- Full resolution (bdcb856c, one run, 7 to 31 min a change, up to 11.9 GB): 9 of 10 changes pass, and the tenth fits no part.
  Lighter than quick, and closer to the limit. The scorer first read the baseline and three changes as near misses at 1.84 to 1.90: it read stress up to
  0.4 mm outside the part, fixed in 269d8265 and d166230f.

  | change | base mount | forearm |
  |---|---|---|
  | baseline | 9.0, 2.05, 31.1 min | 12.5, 2.96, 10.1 min |
  | move-hole | 11.0, 2.02 (77703672, minutes not measured, scored before the fix) | 12.6, 2.82, 6.6 min |
  | stretch-10 | 10.2, 2.08, 18.4 min | 15.3, 2.39, 18.9 min |
  | material-abs | 6.8, 2.29, 13.5 min | 9.3, 2.65, 16.6 min |
  | load-side | 9.7, 2.06, 22.5 min | 24.7, 2.18, 18.9 min |
  | load-x2 | no part, and none fits (solid: 1.57) | 18.0, 2.04, 30.8 min |
  The base mount's move-hole first gave no part: the benchmark's edit had drawn a design space that crosses itself (fixed in
  77703672, so that row is from a later run). The quick row used the same space and still passed; the other parts' were sound.
- **Held out** (reported, never used to shape a fix; e642bf65, one quick run, one worker at a time, scored again at 434fefd5). 6 of
  their 9 changes are made: 2 pass, 2 are near misses, 2 fail. The run hit its time limit before the other three.

  | change | `syringepump-carriage-stall` (PLA) | `so101-upper-arm-stall-sls` (PA12) |
  |---|---|---|
  | baseline | 19.4, 2.25, 25.9 min | 18.5, 3.83, 15.2 min |
  | move-hole | **fails**: 21.3, 1.37, 9.5 min, not settled (1.56 on 120k) | not run |
  | stretch-10 | does not apply | not run |
  | material-abs | **near miss**: 17.8, 1.996, 7.1 min, not settled (2.45 on 120k) | not run |
  | load-side | **fails**: 18.8, 1.22, 56.9 min, not settled (1.52 on 120k) | 20.6, 3.57, 13.1 min |
  | load-x2 | 56.1, 2.19, 75.2 min, not settled (2.76 on 120k) | **near miss**: 18.5, 1.92, 5.2 min |
  The run's own reading passed every row that does not pass here (2.29 to 2.69 on the carriage). The designer's carriage weighs 57.9 g and fails its own
  study at every change: 373 mm^3 of it is in a keep-out. The upper arm weighs 119 g as drawn.
- The agent arms have not been run on these parts.
