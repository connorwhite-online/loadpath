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
