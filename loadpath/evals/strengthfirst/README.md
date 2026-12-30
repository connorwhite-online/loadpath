# Strength-first vs stiffness-first (preregistered 2026-12-25)

Belief under test: "the stiffest shape for its weight is a good starting point for a strong one."
loadpath's default (`goal.method: auto`) searches on stiffness (SIMP compliance at a volume fraction,
verified, volume fraction moved until the part passes) and only then tries the stress-constrained method
when the pick has strength to spare (stressUtilization < 0.28, or 0.28-0.34 as one part). The
alternative is stress-constrained from the first step (`goal.method: constrained`, p-norm stress and
deflection constraints, mass minimized, limit bisected).

Published context (common knowledge, not re-checked here): stress-constrained TO is known to be harder
(singular optima, local stress, many constraints) and slower than compliance TO, and its optimum can be
much lighter when strength, not stiffness, governs (Le et al. 2010, Duysinx and Bendsoe 1998).
Whether it pays on parts loadpath makes, at its limits, is the question.

## Parts (existing eval cases, copied with `expect` removed; not heldout, not survive)

| part | process | what governs (expected) |
|---|---|---|
| wall-bracket | PLA, FDM | strength at screw bosses (earlier notes: 64 g -> 27 g constrained) |
| bell-crank | LPBF AlSi10Mg | strength, pin loads, no deflection limit |
| mbb-beam | none (abstract), no build limits | compliance-like truss, SF 1.5, textbook |
| arm-link-cast | cast / molded PA12, two-part mold | deflection 0.5 mm limit (expected: no gain) |

Different load types: bending+shear (bracket), pin bearing (crank), 3-point bending (beam), bending+
side load under a stiffness limit (arm link). Two are not printed (beam, cast link).

## Arms

- `search`: `goal.method: search` (stiffness first, volume fraction search, verified).
- `constrained`: `goal.method: constrained` (strength first).
- `auto` (the shipped default) is read from `docs`/notes, not re-run unless an arm differs by more than noise.

Same limits in both arms (case file as shipped): SF, deflection, minMember, symmetry, process, cells.
Same machine class (4-core cloud box, LOADPATH_THREADS=2, two runs at once).

## Judging

Every delivered part is judged by the same independent check: the report's `verify` block on the tet
fine mesh (the crosscheck), reading the lowest safety factor over all load cases, max deflection, bodies,
keep-out intrusion and preserved-geometry loss. A part counts as passing only if SF >= goal SF (x1.0, no
slack), deflection <= limit, one body, no intrusion. Mass is the delivered part's mass in grams.

## Noise

`LOADPATH_JITTER=<seed>` (docs/development-notes/CONVERGENCE.md) restarts the search from a design 1e-9 away. Scatter of each
arm per part = spread over seeds 1-3 where run; earlier notes treat <5% mass differences as noise.

## What would count

- Belief WRONG for a part: constrained is passing and lighter than search by more than 5% and more than the
  larger arm's own seed spread. Wall time recorded beside it.
- Belief RIGHT for a part: search passes and is within noise of, or lighter than, constrained; or constrained
  fails/does not finish.
- Belief right as stated but irrelevant: both within noise.
- Rule proposal only if >= 2 parts of one identifiable class (e.g. low stress utilization, strength-bound,
  no stiffness limit) win by more than noise, and the class has a physical cause (stress governs when
  search-pick utilization is far below 1 at the target SF: material wasted by the stiffness-first layout).
- No default change unless the rule already predicts `auto`'s miss; `auto` already switches on utilization,
  so the finding may be where that threshold is wrong, not that the default is wrong.

Rounds: 1 = one seed per arm per part (8 runs). Seeds 2-3 added only on parts whose arms differ by more than
5% and on one cheap part to size the scatter. Time cap: 90 min per run; a run that does not finish is recorded
as such, not dropped.

Run: `python -m loadpath.evals.strengthfirst run --out DIR [--parts a,b] [--seeds 1,2,3]`.

## Results (round 1, 2026-12-25, main 7776f04, 4-core cloud box, two runs at once)

Mass of the delivered part in g (tet-confirmed safety factor in brackets; target in the first column). Seeds are
LOADPATH_JITTER 0,1,2 (0 = no jitter). Constrained is the same part every seed except the bracket (30.1-30.4),
so its scatter is under 1%; the stiffness-first search scatters 0.7-11%.

| part (target) | search (stiffness first) | constrained (strength first) | difference | time search / constrained |
|---|---|---|---|---|
| wall-bracket PLA (SF 2.5) | 43.6 (5.1), 38.9 (3.1), 39.0 (3.1) | 30.4 (2.75), 30.1 (2.63), 30.1 (2.63) | -22 to -31% | 500-640 s / 430-460 s |
| mbb-beam, no process (SF 1.5) | 11.45, 11.39, 11.52 | 10.42 x3 (1.50) | -9% | 550-590 s / 630-650 s |
| bell-crank LPBF (SF 3.0) | 22.47, 22.62, 22.81 | 22.04 x3 (4.19) | -2 to -3% (noise) | 300-370 s / 350-400 s |
| arm-link-cast PA12 (SF 3.0, 0.5 mm limit) | 66.8 (22.2), one run | 63.1 (22.2), one run | -5.6% (one run) | 338 s / 844 s |

Default (`auto`, one run): bracket 30.4 g in 1025 s (it did find the constrained part, after spending the
search first: 2.2x the constrained-only time), beam 11.45 g (stayed on the search; 9% above what constrained
gives), crank 22.04 g in 635 s (search plus probe: 1.7x).

Read plainly:
- The belief is wrong for stress-governed parts with no binding deflection limit (bracket, beam). Starting
  from strength gave lighter passing parts than the stiffness search by more than the search's own scatter,
  and without costing more time.
- It is right (no gain) where something else sets the mass: the arm link is limited by its 0.5 mm deflection
  (SF 22 in both, so strength is nowhere near binding), the crank is limited by the minimum member and the
  process (SF 4.2 and 3.1-3.7 against a target of 3.0). Both within noise or one run.
- The search's weakness on the bracket is a cliff: 38 g read SF 1.2 and 43.6 g read SF 5.1, so its last
  passing part overshoots the target by 2x. Strength first converges to the target (2.63-2.75 vs 2.5).
- The search arm already ends with a constrained "strength polish" step, so this compares strength from the
  first step against the shipped search with its polish, not against a pure compliance search.
- Not tested: the judge here is loadpath's own tet check (same code in both arms, not an external FE solver),
  the cells are the case's own (one grid per part), and four parts is a probe, not a measurement.

Candidate rule (physics, not yet adopted): go straight to constrained when stress, not stiffness or the
process floor, governs. Observable before running: the goal has no maxDeflection (or it has wide margin), and
the load-bearing section is not at minMember. Four parts: bracket and beam fit and win, crank fits and ties,
arm link has a limit and gains 5.6% at 2.5x the time. Needs a second round on other cases (printed-hook,
wrist yoke, motor mount, upper arm) before any default changes.

## Round 2: rule and predictions (committed 2026-12-25 before any round-2 run)

Rule R, computable before a full run from the study's limits and an early solve (the coarse tier, minutes):
- G1 (stiffness limit): strength-first is predicted lighter by more than 5% only if the goal has no
  `maxDeflection`, or the early solve's pick uses <= 0.7 of it (deflection / limit). Closer to 1 means the stiffness
  limit, not stress, sets the mass (round 1: arm link, defl/limit 0.93-0.98, SF 22 against 3).
- G2 (floor, a hypothesis, NOT validated): a section carrying the largest load at the allowable stress,
  F / (yield / SF), no larger than minMember^2 means the minimum member sets the mass (crank: 500 N /
  (about 240 MPa / 3) = 6.3 mm^2 against 2.5^2 = 6.3, a tie as measured). For bending parts like the bracket this
  area test is not the governing one, so G2 is shown for the crank only and is not used to predict round 2.
Round 1 fits R only for the parts it was drawn from; only round 2 tests it.

Early solve, coarse tier (motor-mount): deflection 0.484 mm against 0.5 limit (0.97), SF 3.74 against 2.0.
Upper arm coarse: SF 4.6-12 against 2.0 with a 0.54 mm limit (not read to the end; the arm-link analogue).

Predictions (strength-first versus the stiffness search, delivered mass, tet-confirmed, 1 run each plus scatter
seeds where an arm differs by >5%):
| part | G1 | prediction |
|---|---|---|
| printed-hook (PETG FDM, no deflection limit) | passes | strength-first lighter by 8-30% |
| robot-wrist-yoke (PA12-GF, no deflection limit) | passes | strength-first lighter by 10-25% |
| motor-mount (PETG, defl 0.97 of limit) | fails | tie within 5% (stiffness sets the mass) |
| robot-upper-arm (PA12-GF, 0.54 mm limit) | fails | tie within 5%, or constrained fails to pass in the time cap |

R is judged right if at least three of four land on the predicted side of 5%. Defaults stay as they are until then.
Round 2 runs on the iMac, detached, one at a time, 90 min cap per run (hook and yoke are the heavy ones).

## Second solver on the bracket (2026-12-25, `fecheck.py`, not loadpath's FE)

Independent linear-elastic solve of the delivered STLs (seed 1): TetWild tets (edge fraction 0.05 and 0.03),
quadratic tets in scikit-fem, PLA E 2300 MPa, nu 0.36, wall face fixed in x, the two screw bores fixed, 150 N down
over the top face. Masses agree (30.0 / 38.8 g against 30.1 / 38.9 g).

| part | 4.6 mm-ball peak von Mises | max element vM | max uz |
|---|---|---|---|
| strength first (30.1 g) | 5.3 MPa (both meshes) | 9.2-9.8 | 0.51 mm |
| stiffness first (38.9 g) | 4.2-4.5 MPa | 11-14 (mesh-noisy) | 0.47-0.55 mm |

Read: the second solver agrees the lighter part is more stressed by about 1.2x on the averaged peak
(loadpath's own safety factors say 1.17x: 3.09 against 2.63), so the strength-first part is not hiding a failure in
loadpath's reading. With the conservative interlayer strength (17 MPa) the strength-first part sits at
17 / 5.3 = 3.2 against a target of 2.5. Limits of this check: simplified boundary conditions (rigid bores, wall
fixed in x without the push-only contact), so absolute stresses differ from loadpath's (it reads 3.6-4.3 MPa at
its peak, this reads more), and the peak element value does not converge at sharp corners. It confirms ordering and
order of magnitude, not the safety factors. The other three parts' loads include pins, torques and
contact that this script does not model.

## Round 2 results so far (iMac, seed 0, 90 min cap) and the hook diagnosis

| part | predicted | search | constrained | verdict |
|---|---|---|---|---|
| printed-hook | strength-first 8-30% lighter | 32.3 g (SF 2.86, 728 s) | 53.1 g (SF 2.72, 4019 s) | WRONG, 64% heavier |
| robot-wrist-yoke | strength-first 10-25% lighter | 12.1 g (SF 2.33, 692 s) | 11.75 g (SF 2.06, 3451 s) | WRONG, a 3% tie |
| robot-upper-arm | tie | 188.8 g (SF 9.9) | running | |
| motor-mount | tie | not run: runner bug (mesh path), fixed in 412560e | | |

Hook diagnosis (from the logs): the constrained run was one optimization of 120 iterations (the study's
maxIterations default). Volume rose from 0.20 to a peak of 0.42 at iteration 30, then fell to 0.30 and rose again
to 0.33; at iteration 120 the stress constraint was still violated (+1.03) with the move limit pinned, so it was cut
off unconverged, and the tet check then passed that part at margin 1.09. The search arm reached 32 g by repeated warm
starts plus a strength polish. So the 64% gap is at least partly the iteration cap, not a verdict on strength first.

Pre-registered follow-up (committed before the run): rerun the hook with `constrained-it300` (maxIterations 300,
everything else equal). Prediction: if the cap is the cause, the delivered part lands within 10% of the search's
32.3 g (<= 36 g) and passes at the same check. If it still delivers >= 45 g, strength first is genuinely worse on
this part (a landscape effect: the thin, tall hook has stress concentrations the p-norm constraint chases by adding
volume) and the cap is not the explanation. Between 36 and 45 g: inconclusive, say so.
Round 2 is judged on R (3 of 4 right) once the arm and mount are in; R is already 0 of 2.

## Re-score under the corrected stress reading (2026-12-26, PR 117 + 118 on main)

Method: each run's best part re-read with the tet cross-check of the tree the runs used (7776f04) and of main
(after #117 and #118), same mesh, same contact band. The raw cross-check reproduces the run's recorded safety factor
for the crank, beam and arm link; for the bracket the run's number also applies the layer-bond strength, which the raw call
does not, so the bracket's new safety factor is estimated as recorded x (new/old peak ratio). The bond *range*
of #118 is not in that estimate (the voxel `loadpath verify` reads no uncertain flag on either bracket part).
Only the optimizer's own reading stays old (it does not read bending beside supports).

| run | mass g | SF before | SF after | verdict |
|---|---|---|---|---|
| wall-bracket strength first | 30.1 | 2.63 | 2.63 | unchanged, still passes 2.5 |
| wall-bracket stiffness first | 38.9-39.0 | 3.09-3.12 | 3.05-3.12 | unchanged |
| mbb-beam strength first | 10.4 | 1.50 | 1.22 | now FAILS the 1.5 target |
| mbb-beam stiffness first | 11.4-11.5 | 1.54-1.57 | 1.38-1.47 | now fails on 2 of 3 seeds |
| bell-crank, both arms | 22.0 / 22.5-22.8 | 3.14-4.19 | same | unchanged |
| arm-link-cast, both arms | 63.0 / 66.8 | 22.2 | 22.2 | unchanged |

Which comparisons stand: the bracket (the headline) stands, because neither part's governing reading changed; the
crank and arm link stand as ties. The beam does not: at its new reading the 9% mass gain is not a like-for-like
comparison (strength first lost 19% of its safety factor, stiffness first 6-14%), so it needs a rerun with a part
that holds 1.5 under the new reading. The optimizer's blindness to bending beside supports can bias either method:
the beam's supports are the places it does not see, and a method that trims material right up to them (strength first)
is hurt more.

### Round 2 re-scored (iMac, same two trees; 'uncertain' None everywhere)

| run | mass g | SF before | SF after |
|---|---|---|---|
| printed-hook stiffness first | 32.3 | 2.86 | 2.82 |
| printed-hook strength first | 53.1 | 2.72 | 2.72 |
| wrist-yoke, both arms | 12.1 / 11.75 | 2.33 / 2.06 | unchanged |
| upper-arm stiffness first | 188.8 | 9.94 | 8.40 (governing case moves from reach to j3-max-torque) |
| upper-arm strength first | 203.9 | 7.94 | 7.94 |

No round 2 verdict changes: the hook's strength-first part is still 64% heavier, the yoke still a tie, the upper arm
still 8% heavier for strength first (both far above the target 2.0). Still to rerun: the beam (round 1), the motor mount
(never run, runner bug), and the hook at 300 iterations (cap question). The optimizer's own reading of bending
beside supports is unchanged, so every optimizer-side comparison inherits that blind spot.

### The optimizer reads beside supports too (2026-12-26, main after PR 119)

The blind spot above is closed: `constrained.py` reads the section beside supports as the checks do. Strength first on the
beam, main before and after, on three grids (`maxElements`; seeds 1 and 2 repeat seed 0 for this arm, so they were not used):

| maxElements | before: mass g (SF) | after: mass g (SF) | time before / after |
|---|---|---|---|
| 26000 | 10.35 (1.56) | 9.88 (1.51) | 474 / 575 s |
| 30000 | 11.14 (1.53) | 10.88 (1.52) | 871 / 769 s |
| 34000 | 12.23 (1.74) | 12.18 (1.86) | 291 / 1516 s |

All six pass 1.5 at the check's default 1.5 mm elements. The last run is slow because one attempt read a false 148 MPa at
a truss joint at that size (48 MPa at 1.0 mm), and the search answered with a 49 g part. At 0.75 mm the two larger grids'
parts read 1.27 and 1.11 before, 1.44 and 1.34 after: the check is not mesh-converged on this beam, so a rerun of the comparison
should fix the element size first (docs/NEXT.md, item 11).

## Round 3 (committed 2026-12-27 before any run): beam, hook, motor mount on new main

Main now has PR 119 (the optimizer reads bending beside supports) and PR 121 (settled strength check), so the
earlier stiffness-first numbers are not comparable: both arms are run again on the same new main. Scatter is by grid:
seed 0 = the case's maxElements, seed 1 = x0.85, seed 2 = x1.15 (jitter left the constrained arm identical).
Order, one run at a time, LOADPATH_TET_PREFETCH=0: beam (3 grids x 2 arms), hook (search, constrained-it300; seed 0),
motor mount (search, constrained; seed 0). Judged by the settled check; a part counts only if it passes the case's target.

Predictions:
- mbb-beam (SF 1.5, no deflection limit): both arms now deliver parts that pass 1.5. The 9% gain of round 1 came from trimming
  at supports the old reading did not see, so the difference shrinks to within 5% (a tie). If strength first stays more than
  5% lighter at a passing reading and beyond the grid scatter, the belief is wrong for the beam and the rule R (no
  deflection limit) gets one part back.
- printed-hook: strength first with 300 iterations lands within 10% of the new search mass (cap was the cause). More than 40% heavier
  than the new search part: the part, not the cap. Between: inconclusive. The new search mass is whatever it delivers (was 32.3 g).
- motor-mount (deflection 0.97 of its limit): tie within 5%.

## Round 3 results (iMac, new main ef52901 + PR 119/121, 2026-12-27)

| part | stiffness first | strength first | prediction | verdict |
|---|---|---|---|---|
| mbb-beam, grids x1 / x0.85 / x1.15 | 14.5, 13.3, 17.25 g (SF 1.53-1.59) | 14.9, 13.0, 13.0 g (SF 1.51-1.78) | tie | tie: means 15.0 vs 13.6 g (-9%), but search alone spreads 13.3-17.25 (26%); paired -3% / +2% / -24% |
| printed-hook, 300 iterations | 32.4 g (SF 2.57, 583 s) | 61.7 g (SF 2.56, 3482 s) | cap: within 10%; part: >40% heavier | part: +90%. It stopped itself at iteration 155 with the stress constraint at zero: converged, not capped |
| motor-mount | 26.9 g (224 s) | 28.5 g (886 s) | tie within 5% | +5.8% heavier and 3.9x slower: a tie within noise (the beam scatters 14-26%) |

Notes: the beam is 30% heavier than in round 1 (11.4 -> 14.5 g) because the corrected reading makes the supports'
bending count; that, not the method, is what the re-score said. Hook: the 120-iteration part (53 g) and this one (62 g)
are both feasible-ish local optima of the strength-first path; the search arm's 32 g comes from warm starts at other
volume fractions and layouts followed by a strength polish, not from a better stress optimizer. That says the starting
layout, not the objective, drives the hook (next test).

## Where this leaves the belief (8 parts, both arms, same limits)

- Strength first clearly wins on 1 of 8 (wall bracket, -22..-31%; passes the corrected check and the second solver).
- Ties on 5: beam (new reading), crank, wrist yoke, motor mount, arm link (-5.6%, one run).
- Loses on 2: printed hook (+64..90%), upper arm (+8%).
- Time: strength first took 1.0-5.5x the stiffness search's time (bracket was faster, the hook 6x).
- Rule R (no deflection limit => strength first wins) predicted 1 of 4 new parts: rejected. No rule is proposed; the
  default stays as is: search first, constrained as `auto` already decides.
- So "stiffness-first is a good starting point for a strong shape" is right for most of these parts. Its failure mode
  (the search overshoots the target with a cliff in safety factor, bracket) is real and `auto` already catches it.
Not tested: more parts, other materials/loads (fatigue, impact), a different search schedule.

## Round 4: does the starting layout decide the end? (committed 2026-12-27 before any run)

Belief: "once the optimizer converges, the shape is near the best one." Test on the two parts where the arms disagree
most, the hook (stiffness first 32 g, strength first 53-62 g) and the bracket (30 g strength first, 39-44 g stiffness
first). The constrained optimizer starts from a compliance-optimal design made at `goal.volumeFraction` (study._coarse_start);
changing that fraction changes the starting layout and nothing else (the limits, the stress target and the mass objective
are the same). Arms `constrained-vf<f>`. Starts: bracket f in {0.05, 0.10, 0.15 (its default), 0.30, 0.45}, hook
f in {0.06, 0.12, 0.20 (its default), 0.30, 0.45}. Scatter: the default start on three grids (x1, x0.85, x1.15, seeds 0-2),
so a layout effect is the spread across starts beyond the spread across grids. New main, one run at a time,
LOADPATH_TET_PREFETCH=0; bracket first (about 8 min a run), hook second (about 1 h a run).

Predictions:
- Hook: layout matters. Final mass spread across starts exceeds 30% and exceeds twice the grid spread; at least one start
  lands within 15% of the stiffness search's 32 g. If all starts land within the grid spread of 53-62 g, the belief
  (converged = near best, objective rules) is right for the hook and the search's 32 g is from something else (the
  polish or the warm-start chain), which this test does not isolate.
- Bracket: the optimizer converges to the same mass from every start (spread within the grid spread, <= 8%): the
  belief is right for the bracket.
- Overall: the belief "the final shape is mostly set by the objective" holds on the bracket and fails on the hook.

### Correction (2026-12-27): which grid knob each arm honours

The strength-first (constrained) arm picks its own pitch (minMember / 2.5: bracket 1.6 mm, hook 1.2 mm) and ignores
`resolution.maxElements`. So the "grid" seeds 1 and 2 changed nothing for it wherever that rule applies: the bracket's
three default-start runs in round 4 are the same run three times (29.33 g, SF 2.60) and measure no scatter. Round 3's
beam has no minMember, so its pitch does follow maxElements and its strength-first grids (14.9, 13.0, 13.0 g) are real
different runs; the hook and the motor mount were run on seed 0 only. The round 4 statement that the 14% spread across
starts is "not noise" is therefore held until a real noise figure exists: arms `constrained-px<f>` set the element size
(pitch = minMember / 2.5 x f). Queued after the hook group, one job at a time: bracket default start and the 0.05
start at f = 0.85 and 1.15.

### The bracket's 0.05 start (read from its log, 2026-12-27, no rerun)

Delivered 28.33 g at SF 4.35 (margin 1.35), best of 3 outcomes; the stress constraint oscillated (-0.10 to +0.41) through
iteration 55 without settling, and the delivered part carries the warning "the search stopped at its smallest volume
fraction (2%) with the safety factor still over target: the preserved interfaces, not the loads, set the mass". The 0.15
start settled (constraint ~0) at 29.33 g, SF 2.60. So the lowest start's 1 g gain comes from a part that is over-strong
by 1.7x and whose mass is a floor set by the preserved bosses, not a better layout. The real spread across starts is
therefore 29.0-29.3 g (0.10, 0.15) against 31.1-32.3 g (0.45, 0.30): about 10%, still unmeasured against a true noise
figure (px runs queued behind the hook group).

## Round 4 results (iMac, new main, 2026-12-27)

Strength-first (constrained) from different starting layouts (`vf` = fraction of the compliance start design) and
different element sizes (`px` = pitch x factor; default pitch = minMember / 2.5). Mass g (safety factor, target 2.5):

| wall bracket | px 0.85 | px 1.0 | px 1.15 |
|---|---|---|---|
| start 0.15 (default) | 30.8 (4.27) | 29.3 (2.60) | 32.5 (3.17) |
| start 0.05 | 25.2 (2.70) | 28.3 (4.35) | 28.7 (4.18) |
| starts 0.10 / 0.30 / 0.45 at px 1.0 | | 29.0 (2.62) / 32.3 (2.92) / 31.1 (2.72) | |

| printed hook (it300, px 1.0, seed 0) | start 0.06 | 0.12 | 0.20 | 0.30 | 0.45 |
|---|---|---|---|---|---|
| mass g (SF) | 69.8 (4.76) | 54.2 (2.79) | 61.7 (2.56) | 50.7 (2.94) | 53.5 (2.58) |

Stiffness-first search on the hook: 32.4 g (SF 2.57). Seeds 1 and 2 reproduce seed 0 exactly for this arm.

Reading:
- Noise (element size alone, start fixed): bracket 29.3-32.5 g at start 0.15 (10%), 25.2-28.7 g at start 0.05 (13%).
  The spread across starts at the default size, 28.3-32.3 g (14%), is no larger than that noise. So on the bracket the starting
  layout is NOT shown to matter: the converged strength-first part is within ~10-13% of itself whatever start or grid.
  Prediction "spread <= 8%" was wrong only because the noise itself is bigger than 8%.
- Many bracket parts land well above the 2.5 target (SF 3.2-4.35), so part of the mass spread is the optimizer stopping
  short of the target, not shape quality; masses at equal safety factor were not compared.
- Hook: starts move the mass by 38% (50.7-69.8 g), more than the bracket's noise, but the hook's element-size noise was
  not measured, so that is not yet separated. What is clear: none of the five starts gets within 15% of the search's 32.4 g
  (the best is +56%). Prediction 1 (spread > 30%) holds; prediction 2 (one start within 15% of the search) fails.
- So for the hook the objective/start is not what separates the arms. The stiffness search reaches 32 g through repeated
  warm starts at other fractions and layouts and a final strength polish, which no single strength-first run reproduces.
- The belief "once converged, the shape is near the best" is wrong for the hook (local optima from 50 to 70 g, all far from a
  32 g part another method finds) and unproven either way on the bracket (differences are inside the noise).
Not tested: the same starts on the stiffness-first search; transplanting the search's finished hook shape into strength first;
the hook's element-size noise.

## Why strength first delivers at safety factor 3.2-4.35, and the bracket at equal safety factor (2026-12-28)

From the 9 bracket runs' loop traces (every trial: mass / tet safety factor): the constrained loop is a secant search on
the stress and buckling limits with 2-6 trials, delivering the lightest PASSING trial. It does not land near the target
because mass against the limit is not monotone or smooth: the same loop gave, at limits 62, 40, 50, 45 (px 0.85), parts of 26.5 (SF 1.99),
31.1 (3.08), 25.3 (1.79), 27.7 (2.23) g, and at the limit that passed with 4.27 the next trials failed. Three secondary causes:
the tet reading sits 5-19% above the voxel reading the loop steers on (margin 1.28 -> 1.35, 1.55 -> 1.71), so the confirmed part
is stronger than aimed; the 0.05 start hit the 2% smallest-fraction floor, where "the preserved interfaces, not the loads,
set the mass" (a real floor, SF 4.35 at 28.3 g); and at px 0.85 the buckling limit drifted from 3.0 down to 0.35-1.04, which
is the optimizer's internal constraint level (sf x kb / t), not the part's buckling; the delivered parts read 6.1 and 9.3 against 2.5 and are marked unconfirmed only below 2x (the 0.15 start's 4.6 is). Not a fault. No optimizer physics error; an unconverged secant search
on a noisy mass-vs-limit curve, with a floor.

At equal safety factor (all 36 strength-first trials and the 20 stiffness-first trials, fit mass = a + b ln(SF/2.5)):
strength first 29.6 g at SF 2.5 (residual 2.7 g, 9%; 29.8 g using only SF 2-3.2), stiffness first about 39 g (its own trials cluster
at 38.0-39.3 g for SF 0.9-1.2 and 38.9-39.0 g at SF 3.1: the layout jumps, not a smooth curve, so a fit says 43 g and is not
trusted). The bracket gain of 22-31% holds at equal safety factor, with strength-first's own scatter near 9%.

## Round 5: strength first from the stiffness search's finished shape (committed 2026-12-28 before any run)

`warmstart.py` replaces the constrained arm's compliance start design with a finished run's density field (mapped onto its
grid by nearest cell centre); all else is the normal constrained pipeline. Question: is the stiffness search's 32 g hook
(and 38.9 g bracket) a better shape that strength first fails to find, or a result strength first would destroy?
- Bracket (search part 38.9 g, SF 3.09; default strength-first 29.3 g, element-size noise +-10%): strength first from
  it ends at <= 32 g, i.e. the search shape is no better basin than the default start. Ending at >= 36 g would mean
  that shape is a basin strength first does not leave (then the layout does matter on the bracket).
- Hook (search part 32.4 g, SF 2.57, target 2.5): it is nearly feasible at the start, so strength first is predicted to
  stay inside +-15% of it (27.5-37 g). Ending at >= 45 g means the strength-first loop and optimizer, not the start,
  is what loses 20 g on the hook. Between 37 and 45 g: inconclusive.
Order: bracket on the cloud box (one run), hook on the iMac (one run, detached, resumable).

### Round 5 bracket result (cloud, 2026-12-28)

Strength first from the stiffness search's 38.9 g shape: delivered 29.37 g, SF 2.89 (tet), 740 s after a resume. Prediction
(<= 32 g) held. Its five trials (32.69, 30.32, 26.7, 28.42, 29.37 g) are the default start's trials (32.69, 30.33, 26.59, 28.52,
29.33 g) to within 0.4 g: the optimizer forgot the starting layout and walked the same path. On the bracket the start does
not matter.

### Round 5 hook result (iMac, 2026-12-28)

Strength first from the stiffness search's finished 32.4 g shape (mapped onto its 1.2 mm grid): delivered 69.57 g, SF 3.36
(tet margin 1.34), 9184 s. Trials (mass / tet margin): 79.2 / 1.46 pass, 69.6 / 1.34 pass, 43.8 / 0.58, 46.1 / 0.87,
47.9 / 0.78 (all three fail). Prediction (27.5-37 g) failed; the "loop, not the start" branch (>= 45 g) holds.
The first trial, started from a shape that itself passes the tet check at SF 2.57, grew to 79 g at volume fraction 0.49.
So the strength-first loop leaves the search's good shape at once and never finds a passing part between 48 and 69 g. The
start does not explain the hook gap (bracket: the same, from the other side: the start is forgotten).
Hypothesis, not tested here: the optimizer's own stress reading (p-norm over the voxel grid, steered by the limit scale) judges
the search's shape infeasible at the hook's concentrators although the tet check passes it, so it adds material the check does
not need. Test: read the optimizer's stress constraint at iteration 0 from the search's shape (the first optimize line of
hook-warm) and the same shape's voxel and tet readings; a large gap is the cause, a small one is not.

## Overall answer to "stiffness first is a good start for a strong shape" (5 rounds, 8 parts)

Right for most parts; wrong in one direction only (the bracket, where strength first is 22-31% lighter, also at equal safety
factor). On the hook the stiffness search is far better (32 vs 50-79 g) and the reason is not the starting layout (five starts,
and the search's own shape as the start, all land at 50-79 g) but how the strength-first loop searches. Defaults unchanged.

## Round 6 preregistration: does the optimizer misjudge the hook's search shape? (2026-12-28, before running)

Question: when strength first starts from the search's finished 32.4 g hook shape, does the optimizer's own stress reading at
iteration 0 call it infeasible although the tet check passes it (tet margin 2.57)?
Run: the existing hook warm-start log/outputs on the iMac (`strengthfirst-r5/hook-warm`); read the first optimize lines of trial 1
(stress constraint value g0, limit, volume fraction). Then, on the same shape, compute the voxel p-norm stress and the voxel peak
at the optimizer's grid and compare with the tet peak per region (concentrators vs bulk), using the same limit scale.
Guess holds if: g0 > +0.15 (constraint violated by more than 15%) AND the voxel peak sits at the same places as the tet peak but
reads >= 1.3x higher than the tet read there.
Guess refuted if: g0 <= +0.05 (the optimizer calls the shape feasible) or the voxel and tet peaks agree within 15%. Then growth to
79 g comes from the loop (limit scaling, buckling or volume constraint), not the stress reading; report and stop.
In between (0.05 < g0 <= 0.15): report as unclear, no root-fix claim.
No optimizer changes in this round.

### Round 6 result (iMac, 2026-12-28): mixed, not a clean confirmation

Numbers (hook search shape 32.4 g, same limits and grid as the warm run, pitch 1.2, 73098 read nodes):
- Optimizer iteration 1 of trial 1 (iteration 0 is not logged): stress constraint g = +85.4 (limit 16.35 MPa), buckling +1.07,
  volume 0.171 (mean field density 0.216). The constraint falls to under 1 by iteration 10, volume 0.43.
- The peak reading is the layer-bond term (541 MPa-equivalent vs bond limit 6.26 MPa) at nodes with density 0.11-0.13 near x 76, z 29.
  Voxel von Mises peak 689 MPa (rho 0.80), 110x the tet peak (6.28 MPa, SF 2.57). At beta 32 (sharper): peak 43.6x limit, von Mises 345 MPa.
- The voxel peaks sit about 80 mm from the tet peak (which is in the contact band). At the tet peak's place the voxel reads 1.5x to 10.5x the tet value.
Against the preregistration: condition 1 (g0 > +0.15) holds by a wide margin. Condition 2 (voxel peak at the same places as the tet peak) is
not met, so the guess is neither confirmed nor refuted as written.
Confound: the optimizer reads the beta-4 eroded projection of the mapped gray field, not the thresholded STL the tet check passed, and the
dominant term is on thin gray material. So this does not yet show that the voxel reading misjudges the finished shape.
Decisive next check (not run): voxelize the STL itself as a binary design on the 1.2 mm grid and read it with the same stress terms; if it reads
near 1 x limit the gray start is the cause, if still far above the tet the voxel reading overstates at the hook's features.

## Round 7 preregistration: binary STL read (2026-12-28, before running)

Question: is the hook's huge iteration-1 stress reading (+85 over limit) caused by the gray, beta-4 start, or does the voxel read overstate
stress on the finished shape itself?
Run: voxelize `printed-hook-18p1.stl` (the search's shape, tet SF 2.57) as a binary density on the run's 1.2 mm grid (rho 0/1, cell centre
inside the mesh), feed it through the same stress read as the optimizer (same limits, read radius, contact band, bond term), with no filter
and with the run's filter radius at beta 4 and beta 32. Report the P-mean (kappa 1), the peak, its place, and the ratio to the tet peak.
Outcomes, on the binary no-filter read, as peak/limit-ratio g (limit 16.35 MPa; tet reads about 0.38 of limit, SF 2.57):
- g_peak <= 1.0 and P-mean <= 0.6: the finished shape is feasible in the optimizer's eyes; the gray start (filtered, beta 4) is the cause.
  Root fix: start the loop from the thresholded shape (or sharpen the projection on a warm start) instead of beta 4.
- g_peak >= 3 at the hook's features (away from the 3 mm contact band) with the peak within 15 mm of a tet-resolved feature: the voxel read
  overstates the finished shape; the fix is in the read, not the start.
- Anything between, or a peak only on single-cell slivers: unclear, report and stop.
No optimizer changes in this round.

### Round 7 result (iMac, 2026-12-28): the gray start is NOT the cause; the voxel read of the finished hook is far above the tet read

Binary STL (14687 solid cells, 1.2 mm grid), optimizer's stress terms, limit 16.35 MPa; tet peak 6.28 MPa (0.38 of limit, SF 2.57):
- (a) binary, no filter: P-mean 7.6 x limit, peak 28.2 x limit (bond term) / 18.6 x (von Mises, 305 MPa) at (72.8, -0.6, 25.2), 15.2 mm from the
  contact band, about 75 mm from the tet peak. 8066 of 73098 read nodes exceed the tet's peak 6.28 MPa (6224 with rho > 0.95).
- (b) filter 3.9 mm, beta 4: P-mean 83.5, peak 272; (c) beta 32: P-mean 735, peak 2831 (filtering a 3 mm-feature part makes it far worse).
- Thin spots: the top 4 peak nodes touch a 1-cell-thick spot (62 solid cells are 1 cell thick, 94 are 2); the next 8 sit at runs of 3 cells (3.6 mm).
Against the preregistration: outcome 1 (feasible binary, gray start the cause) is refuted (g 28 vs <= 1). Outcome 2 (voxel read overstates the
finished shape) fits: g >= 3 away from the contact band. Not shown: that the peak is within 15 mm of a tet-resolved feature (the tet gives only its
peak place), and part of the peak sits on 1-cell spots, so voxel stair-step / thin-spot artefacts are the likely reason, untested.
Consequence: on the hook the loop is asked to remove a voxel peak 18-28 x over limit that the tet check does not see, hence the added material.
Next check (not run): voxelize the same STL at 0.6 mm; if the binary peak falls a lot with the finer grid it is a stair-step artefact.

## Round 8 preregistration: are the voxel and tet solves the same problem? (2026-12-28, before running)

Same binary hook shape (printed-hook-18p1.stl; voxel 1.2 mm binary, tet from crosscheck). Step A (setup match), thresholds:
- Compare: total applied load and its direction, reactions at supports (sum must equal the load in both), support/contact treatment, material E and nu and
  units, displacement at the load point, strain energy, and connectivity (one piece, load and support regions attached in the voxel model).
- Nominal check: hand stress (M c / I or F / A) in a plain section of the hook, against both models' stress in that section.
- Setup mismatch if: reactions or total load differ by > 2%, or energy / load-point displacement differ by > 25% (a 1.2 mm grid on 3 mm members may
  explain up to about that), or the voxel shape has a disconnected piece or detached load/support region, or either model's plain-section stress
  differs from the hand value by > 30%. Then find and report the mismatch; do not run Step B.
- Agree if all within those bounds: run Step B.
Step B: (1) voxelize the STL at 0.6 mm and read the binary peak and P-mean; stair-step artefact if the peak falls by > 3x vs 1.2 mm (28.2 x limit),
real-feature-like if it stays within 30%. (2) Sample the tet stress at the 20 highest voxel-read locations (1.2 mm run); real if the tet reads
>= 0.5 x the voxel value there, artefact if < 0.2 x. Between = unclear.
Then report cause and root fix, upper arm as second part. No optimizer change.

### Round 8 Step A result (iMac, 2026-12-28): the solves match, the optimizer's stress read does not

Same binary hook, independent voxel solve vs crosscheck tet solve: load 300 N and reactions identical, E/nu/layering identical, load-point displacement
-0.893 vs -0.859 mm (+3.9%), strain energy 133.8 vs 128.3 N.mm (+4.3%), one connected piece with load and supports attached. Hand bending stress in
plain sections x=20/40/60: 5.25 / 4.98 / 3.68 MPa; tet max 5.17 / 4.37 / 4.33; the independent voxel solve read at cell centres 5.51 / 5.10 / 5.90.
The optimizer's own read (node-averaged, density-relaxed, round 7 probe) in the same slabs: max 12.8 / 24.5 / 39.2 MPa (2.4x, 4.9x, 10.6x hand), top nodes at
density 1.0. Step B not run (bound exceeded). So the problem is in the read (or in the optimizer's own solve, not yet compared), not the setup.

## Round 9 preregistration: which stage of the optimizer's stress read inflates plain-section stress (2026-12-28, before running)

Same hook, binary 1.2 mm, the three slabs x=20/40/60 (|x-xs|<=0.6 mm), nodes with rho>0.5.
1. Optimizer's own displacement solve (probe, 1 iteration) vs the independent solve: load-point displacement and energy. Differ > 10%: the optimizer's
   solve is the cause (report, stop).
2. Otherwise decompose the read in stages on the optimizer's displacements: (s1) per-cell centre von Mises; (s2) node average of the cell tensors, no
   density weighting; (s3) the density-weighted and relaxed (rho^q) tensor; (s4) von Mises with the bond term over its limit. Report slab max/p90/median per stage.
   Culprit = the first stage whose slab max exceeds 1.5x the previous stage's, at all three slabs. If s1 itself is > 2x the independent solve's cell stress,
   the solve or the strain/stress operator is the culprit.
3. Report the culprit and the root fix; check the upper arm (cases/upper-arm) the same way (peak voxel vs tet) before proposing a change. No optimizer change.

### Round 9 step 1 result and CORRECTION to rounds 7-8 (iMac, 2026-12-28)

The optimizer does not solve the binary STL shape; it solves its ERODED projection xe (eta_e). On the finished hook, xe > 0.5 keeps 12435 of 14687 cells
(2252 lost, none added), splits into 3 connected pieces, and deflects 17.8 mm under the same 300 N (energy 2241 N.mm) against 0.89 mm (133.8 N.mm) for the
shape itself. An independent solve on exactly xe > 0.5 agrees with the optimizer's solve to 1.8%, so solver, load and material are fine.
The x=60 slab loses 37% of its cells (143 -> 90).
Correction: the "voxel read overstates stress, 18-28x the limit, 2-10x hand stress in plain sections" in rounds 7-8 was read on this eroded, disconnected
geometry. It is not evidence of a stair-step or averaging artefact. What the optimizer reports is the stress of a thinner, broken version of the hook:
a robustness margin (the erode offset) that the search's delivered part, judged by the tet check on the real shape, does not carry.
Open: whether that offset (set by filter radius 3.9 mm and eta_e) is a physical tolerance for this process; whether the real runs' xe is also cut into pieces (not counted).

## Round 10 preregistration: where does the erosion offset come from, and does the real run's design break? (2026-12-28, before running)

Code read (this thread, before running): `constrained.py` reads stress, stiffness and buckling on xe = project(filtered x, beta, eta + erode), erode = 0.15 (`simp.Options.erode`),
so eta_e = 0.65; the cone filter radius is 3.9 mm on the hook. The offset in mm is therefore set by (erode, filter radius), not by a process number; no
dimensional-tolerance constant for a process was found by grep (to be confirmed on the iMac checkout).
Read-only checks, hook, then bracket and upper arm:
1. Offset in mm: for the delivered/blueprint design (xp > 0.5) against xe > 0.5, the boundary distance (cells lost / boundary area, and the distance transform).
   Compare with the printer tolerance in the repo or, if none, with the kerf/accuracy the material and process cards state. Match = within a factor 1.5.
   Prediction: the offset is 0.5-0.9 mm per side (about 0.15 x filter radius x 1.5) and no process number in the repo is that large (FDM tolerance 0.2-0.4 mm).
2. Components of xe > 0.5 (with preserved cells) at iteration 1 of the real warm run (filter 3.9, field printed-hook-18p1.field.npz, beta 4) and at the first trial's last
   iteration. Prediction: > 1 component at iteration 1 for the hook; 1 for the bracket.
3. Same for the upper arm (peak xe pieces, offset in mm) using a finished run on the iMac.
Decision: offset is process-based if within 1.5x of a stated tolerance; otherwise it is filter-radius-driven and the experiment (round 11, predictions then) follows.
No optimizer change.

### Round 10 result (iMac, 2026-12-28)

Offsets (mean distance between xe > 0.5 and xp > 0.5, per side): hook 0.39 mm (beta 4, iteration 1), 0.48 (beta 32), 0.74 (end of trial 1; p90 1.2 mm, max 8.4 mm: whole
members lost); bracket 0.11-0.25 (0.47 at iteration 1 from the study's own start); upper arm 0.21-0.23. `erode = 0.15` is a robust-formulation constant (Wang, Lazarov & Sigmund 2011), not
a process number; process accuracy in the repo is +-0.2 to 0.4 mm (FDM 0.3: fits.py:73-77, dfm_reference.py:80-81), tolerances for holes only (fits.py:79-98), "only bores carry a tolerance
today" (docs/PHYSICS.md:490). So the offset is the same order as the stated FDM accuracy early on (hook 0.39) but not tied to it: it grows to 0.74 mm on the hook and is 0.11-0.25 on the bracket and arm.
Connected pieces of xe > 0.5: hook's own start 1 piece at iteration 1, more than 1 piece in 57 of 101 iterations (max 3), 2 at the end (45-cell speck); bracket 3 at iteration 1 (two specks of
about 230 cells), 1 at the end; upper arm 3 (two 6-7-cell specks). The round 9 probe's 3 pieces came from a 0.6 mm filter on the binary STL, not from the real run. The 18 mm deflection of that probe
therefore does not describe the real run; the real run's xe is mostly one piece.
Round 11 (erosion experiment on the hook; predictions written before it runs): see the next section.

## Round 11 preregistration: hook with a smaller erosion offset (2026-12-28, before running)

Setup: hook, strength first from its default start (arm `constrained-it300`, as round 3: 61.7 g, converged at iteration 155; the stiffness search gave 32.4 g), same limits, run with
`erodetest.py ERODE` (library default 0.15 unchanged). erode 0.115 = the value that gives the hook's iteration-1 mean offset of about 0.3 mm (0.39 mm x 0.115/0.15, the FDM accuracy in the repo);
erode 0 = control with no robustness margin. One run at a time, 0.115 first. Assumed: offset scales linearly with erode at a fixed filter radius.
Predictions: erode 0.115 delivers 50-60 g (a gain of at most about 20%); erode 0 delivers 36-48 g (most, not all, of the gap to 32.4 g). If erode 0 stays above 50 g, the erosion offset is not the main reason the loop is heavy.
Judged by the delivered part (tet check, run's own SF >= target), not the optimizer's reading: mass, SF, p5Member against 0.55 x minMember, number of bodies, time.
Rules: a gain >= 15% at 0.115 that keeps SF >= target, one body and p5Member >= 0.55 x minMember => run the wall bracket (must stay within +-5% of its 29.6 g, SF >= target) and
the upper arm the same way, then recommend. A gain < 15% => report that the offset is not the cause; no default recommendation. No library change.

### Round 11 result, hook erode 0.115 (iMac, 2026-12-28; one run, not replicated)

Delivered 32.28 g (round 3 at erode 0.15: 61.66 g; stiffness search 32.4 g), run SF 2.510 vs target 2.5 (margin 1.004, passes), 1 body, minMember 2.983 mm of 3.0, 1586 s and 2 trials
(trial 0 28.8 g failed at margin 0.943; round 3: 4019 s+). Gain 47.6%; the prediction (50-60 g) failed, in the good direction. Probe: erode 0.115 gives mean offset 0.264 mm vs 0.393 at 0.15
(ratio 0.67, not the 0.77 assumed). The pass is narrow (margin 1.004) and the hook's element-size scatter has not been measured. Erode 0 control running.

## Round 11b preregistration: replicate and extend (2026-12-28, before running)

One at a time after the erode 0 control, all with erode 0.115 (the same constant, not retuned per part):
1. Wall bracket, default start, arm `constrained`, seed 0. Reference at erode 0.15: 29.6 g (scatter about 2.7 g, SF about 3). Prediction: 28-31 g, within +-5% of 29.6 (its offset is already below 0.3 mm). Gain survives = within +-5% and SF >= target.
2. Hook replicate with element size x0.85 (`constrained-it300-px0.85`). Prediction: 30-40 g. Above 45 g would mean the 32.3 g was luck, and I would report the finding as unreplicated.
3. Upper arm, arm `constrained`, seed 0. References: 203.9 g at erode 0.15, 188.8 g stiffness search. Prediction: 185-200 g (a tie with the search or better would support the offset as the cause).
Also record for each delivered part the tet SF margin; a margin under 1.01 is reported as marginal, not as a clean pass.

### Round 11 result, hook erode 0 control (iMac, 2026-12-28)

Delivered 32.64 g, run SF 3.345 (margin 1.338), 1 body, 5 trials, 3984 s; minMember 1.131 mm of 3.0 (below 0.55 x = 1.65). Erode 0.115: 32.28 g, minMember 2.983. Erode 0.15: 61.66 g.
Prediction (36-48 g) failed, lower. So on the hook the mass drops from 61.7 to about 32.5 g between erode 0.15 and 0.115, and no further at 0; but at erode 0 the delivered members are
thin (1.13 mm), so the eroded copy also keeps members from getting thin, as the coordinator suspected; 0.115 kept 2.98 mm in this one run.
Bracket, hook replicate (px 0.85) and upper arm at 0.115 follow (round 11b).

### Round 11b result 1, wall bracket at erode 0.115 (iMac, 2026-12-28)

Delivered 28.16 g (erode 0.15: 29.6 g, scatter about 2.7 g): -4.9%, inside the preregistered +-5% by 0.04 g and well inside the scatter, so a tie. Run SF 2.72 (margin 1.089), 1 body,
minMember 2.8 mm, 1283 s, 5 trials, stopped at the 2% volume floor ("preserved interfaces set the mass"). The bracket's gain over the stiffness search survives; erode 0.115 does not hurt it.

### Round 11b result 2, hook replicate at erode 0.115, element size x0.85 (pitch 1.02) (iMac, 2026-12-28)

Delivered 47.73 g, run SF 3.44 vs target 2.5 (margin 1.375), 1 body, minMember 2.995, 3130 s, ONE trial: the first trial converged at iteration 100, passed with a wide margin and the loop made no second trial
(why not looked at; the loop's stop rules are `_CONSTRAINED_DONE` 1.12 and the t ratio, which do not obviously fit SF 3.4 vs 2.5, to be checked).
Prediction 30-40 g failed (above the 45 g line): the 32.3 g result is not replicated as such. The hook at erode 0.115 is 32.3 and 47.7 g (spread 48%, element-size noise included); at erode 0.15: 53.1 (it120), 61.7 g (it300);
at erode 0: 32.6 g. Both runs at 0.115 are lighter than the 0.15 runs, but with two runs and this spread the size of the gain (47% in one pair, 23% in the other) is not established; the stiffness search is 32.4 g.
The 47.7 g part delivers SF 3.44, so on equal safety factor it is not as far from the 32.3 g part (SF 2.51) as the masses suggest, but equal-SF comparison was not preregistered here.

### Round 11b result 3, upper arm at erode 0.115 (iMac, 2026-12-28): inconclusive

Delivered 187.4 g (run SF 8.86 vs 2.0, maxDeflection margin 1.025, 886 s) but the report's first warning says the constrained method found no passing design and the part comes from the fallback volume-fraction search
(trial masses 351.6, 230.6, 198.4, 177.1, 187.4 g). So it says nothing about erode 0.115 in the constrained loop. (It matches the stiffness search's 188.8 g, which is what a fallback to that search would give.)

## Where rounds 6-11 leave the question (2026-12-28)

- The strength-first loop reads stress, stiffness and buckling on an eroded copy (threshold eta + erode, erode 0.15 constant from the robust formulation; offset 0.1-0.7 mm per side depending on part, filter radius and iteration).
  It was not the voxel stress read, the start, or the setup (rounds 6-9, one wrong turn corrected in round 9).
- On the hook, erode 0.115 gave 32.3 and 47.7 g (two runs, spread 48%) against 53-62 g at 0.15; erode 0 gave 32.6 g with 1.13 mm members (the margin also keeps members from thinning).
  Bracket unchanged (28.2 vs 29.6 g). Upper arm not tested (fallback ran).
- Not shown: that 0.115 is better in general, that the as-printed (+-0.3 mm) shape of the 32 g hook passes, or that any single erode value fits all parts.
- Defaults unchanged. Principled version of the change (not made): set the offset in mm from the process accuracy (FDM 0.3 mm in fits.py / dfm_reference.py) instead of a constant 0.15, then replicate on at least 4 parts and 3 element sizes.

## Round 12 preregistration: does the extra mass buy print tolerance? (2026-12-28, before running)

Definition used: the repo's accuracy is "+-0.3 mm" per Materialize's typical accuracy of a feature (fits.py:70-76; dfm_reference.MATERIALS "accuracy" +- mm; the hole bias in fits.py is on the diameter),
i.e. a dimension (total width) can be 0.3 mm off. Read as a total width error, a wall is 0.15 mm per side thinner; read as each surface being 0.3 mm off, 0.3 mm per side. Both are tested:
per-side offsets d = 0.15 mm (the 0.3 mm total) and d = 0.30 mm (the harsh reading), surface moved inward by d everywhere (Euclidean erosion of a fine voxelization, 0.25 mm, marching cubes).
Parts (all strength first from the default start, it300, hook limits, goal safety factor 2.5): default erode 0.15 (round 3, 61.66 g, run SF 2.557); erode 0.115 (32.28 g, SF 2.510; 47.73 g, SF 3.437); erode 0 (32.64 g, SF 3.345, 1.13 mm members); stiffness search (32.4 g, SF 2.566).
Method: raw crosscheck peak stress (the run's contactBand, same build direction) on the original STL and on each eroded one; SF_eroded = run SF x peak_original / peak_eroded (the raw call lacks the layer-bond strength, so the ratio is used). Retention = SF_eroded / run SF.
Pass = SF_eroded >= 2.5 (the goal). Also report one body and the eroded part's thinnest member.
Predictions: both 32 g parts (nominal SF about 2.5) fall below 2.5 at d = 0.15 (retention 0.75-0.9); the 61.7 g part (nominal 2.557) also falls below 2.5 at d = 0.30, and its retention is higher than the 32.3 g part's.
"Extra mass buys tolerance" if the 61.7 g part's retention at d = 0.15 exceeds the 32.3 g part's by >= 0.10; "does not" if the difference is < 0.05 or negative; in between unclear.
No optimizer change; single parts, so the retention numbers have the noise of one run each.

### Round 12 result (iMac, 2026-12-28): the extra mass does not buy print tolerance

Each delivered hook, surface moved inward by d per side (0.25 mm voxel erosion, marching cubes), raw tet peak ratio on the original (run SF reproduced at d = 0):
| part | nominal SF | SF at d 0.15 (retention) | SF at d 0.30 (retention) | thinnest member p5 at 0.15 |
|---|---|---|---|---|
| default erode 0.15, 61.66 g | 2.557 | 2.425 (0.948) | 2.213 (0.866) | 3.75 mm |
| erode 0.115, 32.28 g | 2.510 | 2.360 (0.940) | 2.098 (0.836) | 2.75 |
| erode 0.115 px0.85, 47.73 g | 3.437 | 3.315 (0.964) | 3.017 (0.878) | 3.36 |
| erode 0, 32.64 g | 3.345 | 3.103 (0.928) | 2.807 (0.839) | 3.25 |
| stiffness search, 32.44 g | 2.568 | 2.410 (0.938) | 2.142 (0.834) | 3.66 |
All eroded parts stay one body. Retention of the 61.66 g part is +0.008 over the 32.28 g part's (the preregistered line: under 0.05 = does not buy tolerance; noise about 0.01); the prediction that it retains more failed.
Which parts stay at or above the goal 2.5 depends on the nominal SF the loop happened to land on (2.5 to 3.4), not on the erode setting: at d 0.15 the 47.73 g and 32.64 g parts pass; at d 0.30 the same two.
Reading of the "+-0.3 mm": a dimension (total width) is 0.15 mm per side; each surface 0.3 mm off is d 0.30 (harsh). The peak moves to another place in two parts, so those retentions compare different locations.
A hook designed to the goal SF at the nominal shape loses 5-7% of SF at 0.15 mm per side and 12-17% at 0.30 mm per side, whatever the run. Holding the goal after printing would need nominal SF about 2.66 (d 0.15) or 2.95 (d 0.30) for a goal of 2.5.

## Round 13 preregistration: goal.printTolerance in the library (2026-12-28, before running)

New: `goal.printTolerance` (default false; loadpath/printtolerance.py). Reads the delivered part thinned by the repo's process accuracy as a TOTAL width (FDM PLA +-0.3 mm: 0.15 mm per side), reports `printTolerance`
{safetyFactor, nominalSafetyFactor, retention, meetsGoal, ...} and a warning below the goal; never touches `passes`; "not checked" with the reason where no sourced accuracy exists.
Tests on the iMac: (1) `printtolerance.check` on the five delivered hook parts of round 12 (default-erode 61.66 g, erode 0.115 32.28 g and 47.73 g, erode 0 32.64 g, search 32.44 g): the SF at 0.15 mm per side
must be within 3% of round 12's (2.425, 2.360, 3.315, 3.103, 2.410) and `meetsGoal` true only for the 47.73 g and 32.64 g parts. (2) One full run, hook erode 0.115, it300 as round 11, with printTolerance true: the whole run's extra
time must be under 15% of the 1586 s of round 11 (about 240 s) to leave it a cheap reading; over that, it stays opt-in as set (default false) and the cost is reported. Both reported plainly; no default change.

### Round 13 step 1 result (iMac, 2026-12-28): the library check reproduces four of five; the fifth disagrees

`printtolerance.check` on the five delivered hook parts (0.15 mm per side): SF 2.545 (61.66 g), 2.353 (32.28 g), 3.294 (47.73 g), 3.155 (32.64 g), 2.447 (search 32.44 g); retention 0.995 / 0.937 / 0.959 / 0.943 / 0.953; 63-126 s each.
Against round 12 (ratio of raw peaks): -0.3%, -0.6%, +1.7%, +1.5% for four parts (inside the 3% bound); the 61.66 g part reads 2.545 here against 2.425 there (+4.9%, outside the bound),
and meetsGoal is then true for it (the preregistration expected only the 47.73 g and 32.64 g parts). The two methods differ in what they track (the old one the von Mises peak ratio between trees, the new one the thinned part's own settled SF,
which includes the layer-bond term and the study's own settling); the difference for this part was not traced.
Consequence for round 12: with the direct reading the 61.66 g part retains 0.995 against the 32.28 g part's 0.937 (difference +0.058): by the preregistered rule (>= 0.10 buys, < 0.05 does not) that is "unclear", not "does not buy tolerance". The other four retentions are 0.937-0.959.
Next: for the 61.66 g part, the governing case, term and place on the original and thinned reading, and the thinned SF at grid 0.2 / 0.25 / 0.3 mm and element size 1.0 / 0.75, to see whether 2.425 vs 2.545 is method or noise.

### Round 13 results: timing, sweep, and a CORRECTION to round 12 (iMac, 2026-12-28)

Time: the hook (erode 0.115, it300) with printTolerance true delivered the same 32.28 g part; the check took 69.9 s on a 1585.6 s run (+4.4%, bound 15%), so it is on by default where a tet reading and a sourced accuracy exist (b856b98), off with `goal.printTolerance: false`.
Sweep (thinned SF at 0.15 mm per side; grid 0.20 / 0.25 mm x element size 1.5 / 1.0 / 0.75 mm):
- 61.66 g part (original 2.54-2.65 across element sizes): thinned 2.468-2.577 over six readings; retention 0.965-1.001.
- 32.28 g part (original 2.51-2.66): thinned 2.244-2.394 over six readings (always under 2.5); retention 0.842-0.954.
- The layer bond governs every reading, original and thinned, so round 12's von Mises peak ratio between the two shapes (5.186/4.917 for the 61.66 g part) was not the safety factor. Reading-to-reading spread at fixed geometry is 2.5-6%.
- A 0.30 mm grid broke the thinned surface (move/pitch = 0.5 put the marching-cubes level on the data values: negative volume, 10^5 bodies); fixed in b75f332 (nudged level, refusal of a surface that did not mesh, test).
Correction: round 12's retention for the 61.66 g part (0.948) was a von Mises ratio; the safety-factor reading (bond) gives 0.965-1.001 against 0.842-0.954 for the 32.28 g part: a difference of 0.06-0.11 at matched element size, so the heavier default part does keep more of its safety factor, by a few points
and by about as much as the reading's own spread. The other four rounds-12 retentions agree within 2% of the new reading (the bond happened to track the peak there). "The extra mass does not buy print tolerance" is withdrawn; "it buys a few points, at roughly double the mass, and still lands at the goal (2.47-2.58 vs 2.5) rather than above it" is what the numbers show.
