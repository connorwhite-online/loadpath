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

## First reading (2026-12-31, ed4524b5, `--quick`, 4-core 15 GB cloud box, one run each)

**Do not quote these rows, or those on issue #133, yet.** Both strength readings behind them were off (2026-12-31): the tetrahedral
check held screw-head clearance walls no screw grips, and the scorer read stress right up to a held bolt, so its answer moved
with the grid. The rows are scored again, and parts picked by the old check made again, once both fixes are on main.

`so-arm-base-mount-stall`, PLA, held at four bolts, servo stall (109.5 N) at the fifth. Mass in g, safety factor, minutes.

| change | cad-edit | loadpath (rebuild) | loadpath-cold |
|---|---|---|---|
| baseline | 56.4, 3.20 | 10.5, 2.32, 17.5 min | same run |
| move-hole | 56.4, 3.11 | 24.3, 2.53, 3.0 min | 31.5, 1.92, 17.2 min |
| stretch-10 | 61.4, 3.08 | 10.7, 1.93, 2.5 min | 12.5, 2.46, 27.7 min |
| material-abs | 51.0, 4.79 | 9.1, 3.00, 3.1 min | 11.9, 4.05, 21.0 min |
| load-side | 56.4, 3.20 | 10.5, 1.99, 0.2 min | 12.4, 1.97, 16.5 min |
| load-x2 | fails, 1.60 | no part | no part |

- Passed at the full safety factor of 2: cad-edit 4 of 5, rebuild 2 of 5 with 2 near misses, cold 2 of 5 with 2 near misses.
  The fifth, load-x2, is too much for the envelope filled solid.
- Peak memory: rebuild 4.8 GB, cold 7.9 GB.
- Before 307a6563 rebuild passed 1 of 5: it kept a part whose hole was in the old place, and crashed on a study that
  names its process as a string.
- Open: moving one hole 5 mm more than doubles loadpath's mass, warm and cold. The baseline search ran with an x symmetry
  that the moved hole breaks; whether that is the cause is not tested.
- The agent arms have not been run on these parts.
