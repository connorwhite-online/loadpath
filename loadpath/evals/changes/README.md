# Change benchmark

A requirement of a real part changes. Does a passing part come back, how long does it take, and how much memory? The
follow-up to `evals/survive` (three written-out briefs, agents only), made to be re-run by anyone without an agent.

```
pip install -e ".[render,crosscheck,step]"
python -m loadpath.evals.changes.run --list
python -m loadpath.evals.changes.run so-arm-base-mount-stall            # all changes, plain CAD against loadpath
python -m loadpath.evals.changes.run so-arm-base-mount-stall --changes move-hole --arms loadpath,loadpath-cold
```

- **Parts**: the loaded cases of `evals/truth/manifest.json`, pinned CAD with loads derived from physics.
- **Changes** (`edits.py`): `load-x2`, `load-side`, `material-abs`, `move-hole`, `stretch-10`. Rules, not per-part
  definitions: a hole moves by its own diameter, the length grows 10%. A change a part cannot take says why (n/a).
- **Arms**: `cad-edit` is the designer's part with the same edit made in CAD and nothing resized, the floor a
  tool has to beat. `loadpath` rebuilds from its own baseline; `loadpath-cold` starts over, so the two together price a warm
  start. `cad-agent` and `loadpath-agent` put a signed-in agent on the prompts in `prompts.py`; `--prep` and `--score`
  do the same with an agent you drive yourself.
- **Verdict**: a separate process reads only `part.stl` and the changed study. An arm's own claim is shown when it
  disagrees, never used. Mass is reported, not judged: `cad-edit` usually passes when the designer left margin, so
  compare mass on the rows where both pass.
- **Cost**: wall minutes and the largest resident memory summed over the arm's process tree. Run one part at a
  time on an idle box and quote the box. `DIR/results.md` is the table; finished rows are kept, `--redo ARM` repeats them.

What to distrust:

- The validator is loadpath's own `verify`, so it shares loadpath's modelling errors, for every arm. `evals/survive/independent.py`
  is a check by a second solver on one part.
- The envelope is the original part, so loadpath can only remove material from it: no arm may grow a rib outside.
- `load-side` on a case loaded by a servo's torque turns that torque about another axis, which stands for a knock, not
  for something the servo can do.
- `--quick` (the default) is loadpath's coarse grid. Compare quick with quick.
- These cases are in the open; do not tune the library to a row here, and never edit a change to get a pass.

## First reading (2026-12-31, ed4524b5, `--quick`, 4-core 15 GB cloud box, one run each)

`so-arm-base-mount-stall`, PLA, held at four bolts, servo stall (109.5 N) at the fifth. Mass in g, safety factor, minutes.

| change | cad-edit | loadpath (rebuild) | loadpath-cold |
|---|---|---|---|
| baseline | 56.4, 3.20 | 10.5, 2.32, 17.5 min | same run |
| move-hole | 56.4, 3.11 | 24.3, 2.53, 3.0 min | 31.5, 1.92, 17.2 min |
| stretch-10 | 61.4, 3.08 | 10.7, 1.93, 2.5 min | 12.5, 2.46, 27.7 min |
| material-abs | 51.0, 4.79 | 9.1, 3.00, 3.1 min | 11.9, 4.05, 21.0 min |
| load-side | 56.4, 3.20 | 10.5, 1.99, 0.2 min | 12.4, 1.97, 16.5 min |
| load-x2 | fails, 1.60 | no part | no part |

- Passed: 4 of 5 for every arm. The fifth, load-x2, is too much for the envelope filled solid. A pass needs 0.9 of the target
  (1.8 here), so four of the eight loadpath passes sit just under 2.
- Peak memory: rebuild 4.8 GB, cold 7.9 GB.
- Before 307a6563 rebuild passed 1 of 5: it kept a part whose hole was in the old place, and crashed on a study that
  names its process as a string.
- Open: moving one hole 5 mm more than doubles loadpath's mass, warm and cold. The baseline search ran with an x symmetry
  that the moved hole breaks; whether that is the cause is not tested.
- The agent arms have not been run on these parts.
