# How loadpath is evaluated

Every claim loadpath makes is checked against something outside itself, and each page says against what. This page is the map. Counts below come from the repo as of 2026-12-31; the label for each model is in [VALIDATION.md](VALIDATION.md).

## The layers

| Layer | What it asks | Where | Size |
|---|---|---|---|
| Closed-form answers | Does the solver match beam theory, Lamé, Euler, the elastica? | `tests/` (264 test files) | in CI on every push |
| Published experiments | Does a published physical test, rebuilt from its stated geometry and material with nothing fitted, come out within its measured error? | `loadpath/evals/published/` | 21 datasets: 7 structural (bending, layer bond, notched PLA, buckling), 6 fatigue, 4 creep, 4 warp (incl. NIST AM-Bench) |
| A second solver | Does a delivered part read the same on an independent mesh and solver? | every `loadpath run`; CalculiX cross-check (`crosscheck` extra) | every delivered part |
| Optimizer benchmarks | Does the optimizer reach the published codes' compliance on textbook problems? | `loadpath/benchmarks/`, [BENCHMARKS.md](BENCHMARKS.md) | MBB, L-bracket, cantilever, bridge, mechanism problems (top88, top3d, Sigmund) |
| Eval cases | Does a part we have iterated on still pass, and has it got heavier? | `loadpath/evals/cases` + `baselines/` | 26 cases (16 in the full baseline) |
| Real designer parts | Does fit, surfacing and strength hold on CAD someone else drew? | `loadpath/evals/truth/`, [TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md) | 59 open parts, 14 industries (robotics 11, consumer electronics 11, home objects 6, machine tools 5, lab instruments 5, aerospace 4 ...), licences pinned in `manifest.json` |
| Briefs | Can an agent turn a plain brief into a passing part? | `loadpath/evals/briefs/` | 41 briefs across FDM, SLS/MJF, resin, LPBF, casting, milling, multi-material |
| Requirement changes | When a requirement changes, does a passing part come back, and at what cost? | `loadpath/evals/changes/` | 5 change kinds on the truth parts, against plain CAD edits |
| Surfaces | Do exteriors hold their grade (zebra, blends, curves)? | `loadpath/evals/surfaces/` | 5 case files |
| Held-out parts | Does a part loadpath has never seen come out right first time? | `loadpath/evals/heldout/` | 38 studies in 5 batches, written cold from SKILL.md alone |

## The held-out set

Nobody tunes on it. A fix has to follow from physics or from the problem statement, be checked on other parts, and only then measured here. A case that was a wrong problem statement stays as written, because an agent will write the same mistake. Rules and every run are in [loadpath/evals/heldout/README.md](../loadpath/evals/heldout/README.md); the gaps it exposed are in [GENERAL-DESIGN.md](GENERAL-DESIGN.md).

## What fails today

- Held-out parts do not all come out right first try. In the fourth batch of six, two did, and two false passes were caught (a wrench whose hex socket was glued, a pulley whose bearing was the only support).
- Published tests of other people's prints are the evidence behind the strength, fatigue, creep and warp models ([VALIDATION.md](VALIDATION.md); an optional calibration kit is in [CALIBRATION.md](CALIBRATION.md)).
- Antennas, ducts in turbulent flow and heat-exchanger performance have no matched published measurement yet.
- Surfacing grades (Class A) are early work; some panels fail their grade.
- Interior layouts around real components (the sensor puck) are being reworked after review.

## Run it

```bash
python -m loadpath.evals.run                       # eval cases
python -m loadpath.evals.truth.run --tier fast     # real parts, offline, about a minute
python -m loadpath.evals.heldout list              # held-out set
python -m loadpath.evals.changes.run --list        # requirement changes
```
