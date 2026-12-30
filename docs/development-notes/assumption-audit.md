# Assumption audit

State as of 2026-10-30 (main ad38801). Every stage of loadpath was built on
a choice that was reasonable at the time and then stopped being questioned.
This page writes those choices down, asks what a 10x better answer would
look like, and ranks the answers by payoff against effort. It is meant to be
re-run: the checklist at the top is the reusable part, the audit below is one
pass of it.

## The checklist

Apply it to any stage, module or workflow before deciding it is done. For
each question, write the assumption in one line, then the best alternative
you can think of, then a rough payoff (what number moves, by how much) and
effort (S: a day, M: a thread, L: several threads).

1. **Hardware.** What machine does this assume (4 CPU cores, float64, one
   process, RAM)? What if it had a GPU, 100 cores, or 10x the memory? What if
   it had to run on a laptop in 10 seconds?
2. **Algorithm.** Is this the method from the first paper we read? What do
   the best published codes (and commercial tools) do now? Is a solve
   converged tighter than the decision it feeds needs?
3. **Representation.** Are we storing the thing in the form the next stage
   needs (voxels vs fields vs meshes vs B-rep)? How much is lost converting
   between forms, and could the conversion disappear?
4. **Proxy vs goal.** Are we optimizing the thing the user cares about
   (print time, cost, measured strength) or a stand-in (compliance, mass,
   voxel stress)? How big is the gap, and is it measured?
5. **Conservatism.** Where do we add margin "to be safe"? Margin on a
   printed part is mass and print time. Is the margin measured or guessed?
6. **Inputs.** Who supplies the inputs (loads, design space, material), how
   do they know, and what happens when they are wrong by 30%?
7. **Ground truth.** What would prove this stage right or wrong? A
   reference solver, a published benchmark, a printed and broken part? Do we
   have it?
8. **Human in the loop.** Where does a person (or an agent) still have to look,
   zoom, or judge by hand? Can that judgement become a metric?
9. **Feedback speed.** How long from a change to knowing whether it helped?
   What would make that 10x shorter?
10. **Coverage.** What cases is this tuned on? Would it hold on parts we have
    never seen (not robot-arm)?

A finding is worth a thread when the payoff is a number we report (mass,
SF, time, pass rate) moving by 20% or more, or a whole class of parts
becoming possible.

## Ranked findings

Payoff: H (a headline number moves 20%+ or a new class of parts), M (10-20%
or a clear workflow win), L. Effort: S/M/L as above. "Covered" names the
existing workstream that already owns it.

| # | Stage | Assumption | 10x alternative | Payoff | Effort | Covered |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Verification, search | Safety factor is read from voxel stress, which the tet cross-check measured 24-49% conservative | Make the pick on accurate stress: tet/CalculiX confirm of the final pick, or a per-part voxel-to-tet correction, or body-fitted stress recovery at hotspots | H: 15-30% less mass at the same real SF on every part | M | done: `goal.confirm` tet (see stage notes) |
| 2 | Objective | Mass is the cost | Print time, filament and support from a real slicer (Orca/Prusa CLI) as the cost the search minimizes and reports | H for FDM users: time, not grams, is what they pay | M | done: slicer.py, `goal.minimize` ([slicer.md](../slicer.md)) |
| 3 | Export, lattices | Infill and grading are geometry we mesh | FDM: emit 3MF with per-region slicer modifiers (infill density, walls) driven by the stress field, so the slicer grades it; meshed TPMS only where it pays | H: graded FDM parts with no million-triangle meshes, slicer-native | M | done: infill.py, `slicer.grade` ([slicer.md](../slicer.md)) |
| 4 | Ground truth | Material cards are datasheet numbers (now each cited to a named sheet, docs/materials.md); no part has been tested | Calibration loop: coupon generator + a tiny measurement format; the printed robot-arm yoke's stiffness and break load feed material cards and the conservatism factor | H for trust; sets #1's correction | M (needs prints) | partly (a yoke print in progress) |
| 5 | Human QA | Defects are found by a person zooming into renders | A vision-model critic on `render_interfaces` close-ups that files findings as eval metrics (creases, sawn faces, material over seats) | M-H: catches the class of bug numbers missed | S-M | done: loadpath/critic.py, `--critic` |
| 6 | Evals | One ~2 h suite on 14 robot-arm cases, pass/fail | Tiered: 5-min coarse smoke on every push, full suite nightly; Pareto (mass vs SF) score not pass/fail; a procedurally generated case corpus to stop tuning to the robot arm | M-H: 20x faster feedback, less overfitting | M | done: `--tier coarse` (~7 min), pareto.py, corpus.py |
| 7 | Inputs (loads) | Loads are exact vectors the agent writes by hand | Loads derived from the mechanism (URDF / joint torques / pose sweep, as the robot arm's chain.py does ad hoc) and robust to direction and magnitude scatter (worst case over a cone) | H for robot parts: real loads are a pose envelope, not one vector | M | yes: assembly.py (`loadpath assembly`); the robot arm's committed links drop from SF 2.7-4.2 to 0.6-2.1 under swept loads (examples/robot-arm/README.md) |
| 8 | Inputs (design space) | The user draws the design space and keep-outs | Derive them: assembly envelope minus neighbours' swept volumes over the joint's range of motion, fastener access paths | M-H: removes the hardest manual step for agents | M | partly: assembly.swept_keepouts (neighbours' swept volumes); envelope and fastener access still by hand |
| 9 | Optimizer | Gradient descent from a uniform start gives one topology | Several distinct topologies (multi-start, diversity penalty, different filter radii) for the agent to choose from, as Fusion does | M | S-M | partly (warm-start thread) |
| 10 | Solver tolerance | Every inner solve converges to the same rtol | Inexact solves early (tolerance tied to the projection beta and the design change), tight only at the end | M: 1.5-3x optimizer time | S | fold into GPU / scale threads |
| 11 | Hardware | CPU, float64 assembled AMG, 4 cores | GPU matrix-free, mixed precision | H | M-L | yes: GPU offload, scale to millions |
| 12 | Representation | Voxel density -> isosurface -> mesh; delivered part differs from the optimized one | Optimize the implicit field itself | H | L | yes: smooth implicit fields, field-driven design |
| 13 | Physics | Linear static, small strain | Nonlinear, buckling (done); modal / dynamic for robot links (stiffness at speed, resonance with servo control) | M for the robot arm | M | new, lower priority |
| 14 | Heat exchangers | Correlations for h and dp | LBM flow | H | L | yes: flow sim |
| 15 | Search | Outer search re-optimizes per volume fraction | MMA mass-minimization with stress constraints straight to the target (exists in constrained.py) as the default, outer search only to close the verified gap | M: fewer full optimizations | S-M | partly (outcome search thread) |
| 16 | Orientation | Build direction chosen by coarse re-runs | Faster pick | M | S | yes: auto-orientation speed |
| 17 | Export | STL / 3MF mesh is the deliverable | Editable output: STEP via B-rep fitting, or the field graph itself as the editable source (nTop style) | M for CAD users | L | partly (fields) |
| 18 | Dev process | Threads compare runs on different machines | One pinned reference machine per comparison (already a rule), plus stored eval artifacts so a regression is a diff, not a re-run | L-M | S | partly |

## Stage notes

### Inputs and study authoring (spec.py, schema.py)

The study assumes the author knows the loads, the design space and the
material. For the arm that knowledge lives in the arm's repo (`chain.py`,
`v3.py` derive loads from URDF statics at one reach pose with a 1.5x
factor). A robot link actually sees an envelope of poses, accelerations and
payload offsets, and the worst case for one member is rarely the worst case
for another. Loads from a pose sweep, collapsed into a handful of governing
cases, is both more correct and less work for the agent (#7). The design
space is drawn by hand as boxes and cylinders; in an assembly it is the
space nothing else occupies or sweeps through (#8).

### Domain and voxelization (domain.py, verify.voxelize, voxels.py)

Uniform cubic cells everywhere. The thin-pad failures on the hook and
bracket were one cell thick at a support face; a finer pitch near supports
and loads (octree or a two-level grid) attacks that directly and is cheaper
than refining everywhere. Two voxelizers exist on purpose until a
re-baseline (CONTEXT.md).

### FEA (fem.py, mg.py)

Hex8 on the voxel grid, CG with smoothed-aggregation AMG, or matrix-free
geometric multigrid for large grids. GPU and scale are owned (#11). The
remaining assumption is that every solve inside the optimization loop needs
the same tolerance (#10): early iterations at low projection sharpness
change the design by tens of percent per step, so a 1e-2 residual is enough
there.

### Optimization formulation (simp.py, constrained.py, mma.py)

Compliance with a volume constraint is a stand-in for "lightest part that
meets SF and deflection". constrained.py already solves the real problem
with MMA; the outer search in study.py still re-runs whole optimizations
per volume fraction (#15). Both start from one place and return one
topology (#9). The objective is mass; for an FDM hobbyist, print time and
support removal are the cost (#2).

### Constraints and manufacturing (am.py, manufacture.py, processcheck.py)

Overhang control uses a fixed 45 degree stencil. Real printers bridge short
spans, print steeper overhangs with fans, and need supports that a slicer
decides, not a stencil. A slicer in the loop (#2) gives support volume and
print time as measured numbers rather than modelled ones.

### Reconstruction (reconstruct.py)

The delivered surface is an isosurface smoothed after the fact, so the part
verified is not the part optimized and verify has to catch the difference.
Owned by the implicit-field threads (#12). Crease and boundary-cut metrics
came from a person finding defects by eye; that loop is #5.

### Verification and confirm (verify.py, crosscheck.py, study.py)

The search picks the lightest outcome whose voxel safety factor meets the
target, confirmed on a finer voxel grid. The tet cross-check (fTetWild +
P2 or CalculiX) reads peaks 24-49% lower on motor-mount and bell-crank, and
the voxel stress moves with the grid (turret SF 2.41 at 150k cells, 1.92 at
120k). So the margin the search holds is part real, part grid artefact, and
the artefact is paid for in mass on every part (#1). The cross-check runs in
~1-2 minutes on 4 cores, cheap enough to confirm the final pick, and the
GPU thread will make it cheaper.

Done (2026-10-30): with the cross-check installed the search's pick is
confirmed on tets, every voxel safety factor is scaled by that pick's
tet/voxel ratio, and the search steps down until the tet reading meets the
target (study.py, `goal.confirm`). On 7 strength-bound evals, against main
on the same cloud box: MBB 26.4 -> 13.8 g (tet SF 1.70 for 1.5), wrist yoke
25.3 -> 19.8 g (2.43 for 2), wall bracket 57.2 -> 45.8 g (4.06 for 2.5),
fastener bracket 47.3 -> 38.8 g (4.92 for 2.5), bell crank 24.8 -> 24.3 g,
hook 31.3 g both, turret 148.8 g both: 361 -> 323 g in total (-11%), -16%
per case on average. What was learned:

- Voxel is not uniformly conservative. The tet/voxel ratio was 1.03 (yoke)
  to 2.1 (fastener bracket), and the turret went the other way: SF 1.21 on
  tets against 2.54, its peak on the wall of a J1 bolt's driver access 1.3
  mm from the held bore. Three steps up to 0.24 left that wall, and the
  mass, unchanged, so a pick that fails on tets is confirmed on voxels and
  the tet reading goes out as a warning instead of a step up.
- The tet peak needs a contact band of two elements (and no less than the
  voxel one). At the 1.3 mm voxel band the MBB beam's peak was the edge of
  its rigid support and read SF 1.62-2.07 on three meshes of one part
  (fTetWild is not deterministic, even single-threaded); at 3 mm, 3.00-3.05.
  Since 2026-11-10 the peak is the stress averaged over the material's
  length (0.86 mm for the nylons; docs/PHYSICS.md section 8) and the band is
  measured to the regions as drawn: one wrist-yoke surface reads SF 3.65 to
  3.73 on three meshes where it read 3.23 to 3.66.
  A mesh twice as fine moved the peak under 8%, inside the 1.15 allowance.
- The ratio moves with the design (1.39-1.81 across MBB fractions), so
  every step down is confirmed on tets, not trusted to the ratio. Several
  cases stop at a voxel cliff (wall bracket: voxel SF 2.65 at 7.8%, 0.8 at
  7.1%) with the tet reading still well over target: the next gains are
  confirming those neighbours on tets directly, and cut-cell boundary
  stiffness so the voxel reading is closer to begin with.
- Follow-up (2026-10-31): the nearest lighter fraction that failed only on
  its scaled voxel reading is now confirmed on tets before the search stops.
  On current main it ran on the hook (18.8%: tets 2.21 for 2.5)
  and MBB (18.8%: tets 1.29 for 1.5), both rightly rejected; the
  wall bracket's 10.2% and 11.4% read 2.29 and 2.12 on tets, so its pick
  stays at 12.6% (67.8 g, the same as voxel confirm on this main: the
  search landscape moved since 1d500e0, where 7.8% held 4.06). Its designs
  are not monotone in the fraction; that is a search problem, not a
  confirmation one. Fastener bracket 29.6 g (tet 2.81), MBB 15.5 g (1.53).
- Layout search (2026-10-31): below a tet-confirmed pick with margin to
  spare, a warm restart from the pick and a fresh coarse layout are tried
  (3 optimizations at most). Bell crank 24.3 -> 22.4 g (tet 3.72 for 3);
  MBB 12.5 g, fastener bracket 35.5 g, wall bracket 68.7 g and hook 27.2 g
  found nothing lighter: their next fractions down read 2.29-2.42 on tets
  for 2.5 whatever the start, and a 1.5x wider filter broke the part (SF 0)
  on four of five. The non-monotone cases need a different idea than
  restarts: a stress-aware objective (constrained.py) or members sized at
  the hotspot. The hook's 0.176 pick now fails its eval's overhang check
  (4.3% for 4%): a lighter part than the search used to deliver, not a
  restart.
- Stress-aware objective (2026-10-31): the constrained method (MMA with a
  p-norm stress limit, constrained.py) is now steered by the tet reading
  when the cross-check is installed. Against the search on the same main:
  wall bracket 68.7 -> 28.1 g (tet SF 3.00 for 2.5), fastener bracket 35.5
  -> 26.5 g (3.10), MBB 12.5 -> 15.6 g (1.63 for 1.5, worse). On voxels
  alone it gave 27.6 g and 28.0 g for the brackets at tet SF 3.65. Mass
  levels off near 26-28 g on both brackets (the next limit down read
  2.34-2.37), which looks like the minimum member, not the stress limit.
  The search stays the default until the full suite (the robot-arm cases, arm
  links) is measured with `"method": "constrained"`; the hook is
  excluded (print direction).
- Constrained vs search, all strength-bound evals (2026-11-01, one box,
  LOADPATH_WORKERS=1): the constrained method now takes a print direction
  (the AM filter), but wins only the wall brackets (68.7 -> 28.1 g, 35.5
  -> 26.5 g). The search is lighter on MBB (12.5 vs 15.6 g), hook (27.2 vs
  37.9), bell crank (22.4 vs 24.8) and arm link (55.4 vs 59.6); on the robot-arm
  yoke, wrist link and upper arm the constrained run's solve broke down
  (singular factor, or no convergence: a mechanism), and on the turret it
  never passed in 90 minutes (tets SF 0.93-1.24). So the search stays the
  default; running both would double the time to win two cases nothing
  predicts. A constrained study that finds no passing design now falls
  back to the search on the search's own grid (the yoke: 21-24 g instead
  of an error).
- Auto-selecting the method (2026-11-01). The arm crashes had two
  causes. Hinge-connected designs (live cells joined by an edge or corner)
  made the multigrid's coarse factor singular or stalled CG; the multigrid
  path now retries on the full grid with void at E_MIN, as the direct path
  already did. And on the upper arm the p-norm overflowed (stress^8 of a
  design that let go) and handed MMA NaNs; the p-norm is now scaled by its
  peak and MMA guards non-finite input. With that, the yoke's constrained
  run passes at 16.1 g against the search's 23.7 g (SF 2.13 for 2 on
  voxels; 45 min against 21). The upper arm and wrist link no longer crash, but
  find no passing part within 90 minutes on the finer grid.
  The predictor is the search pick's stress utilization (verify's new
  `stressUtilization`: mean nodal von Mises over the 99.9th percentile):
  fastener bracket 0.10, wall bracket 0.11, turret 0.11, MBB 0.19, bell
  crank 0.20, yoke 0.21, wrist link 0.23, upper arm 0.24, hook 0.30, arm
  link 0.33. The brackets idle (90% of nodes under a fifth of the peak):
  one hot corner sets the search's whole part. The arm link and upper arm
  are deflection-bound (0.48 of 0.5 mm; 0.50 of 0.54 mm at SF 11 for 2),
  where the compliance design is already right. So `goal.method` now
  defaults to `auto`: the search (with its restarts and pitch starts), then
  the constrained method when utilization is under 0.15 (0.19 on cut cells, verify's default) and the part is not
  deflection-bound, time-boxed to 3.5x the search, keeping the lighter part
  (`methodChoice` in the result; any constrained failure keeps the search's
  part). Tet-confirmed, against the full baseline on 063c233: wall bracket
  64.4 -> 26.6 g (1883 s vs 381), fastener bracket 41.0 -> 26.4 g (2574 s
  vs 790). At 0.25 the bell crank (23.8 g either way, 2x the time) and the
  yoke (22.0 g either way, 5.5x: steered by tets, constrained found 17.4 g
  at SF 1.3 and then 25.2 g passing; the 16.1 g yoke above was steered by
  voxels and read 2.13 on them) gained nothing, hence 0.15. MBB 15.1 g
  (baseline 14.2, the search alone: pitch noise). The cost is time on idle
  parts the constrained method can't finish: the turret (0.11) gets up to
  3.5x its search for nothing.
- The voxel reading also moves with the cell budget, and most on thin
  sections. Tuning the arm link's field graph (tune.py, 2026-10-30), the
  start part read 0.500 mm deflection on 30k cells and 0.487 mm on 60k, while
  a thinner web candidate read 0.485 and 0.623 (+28%); safety factors moved
  5-20% the same way. A search on the coarse grid alone walks into the
  sections the coarse grid flatters. tune.py now scales coarse readings by
  the start's coarse/fine ratio and re-checks its winners on twice the cells;
  the same drift is likely in any study outcome that sits on a limit with
  members only two or three cells thick.

### Thermal and flow (thermal.py, heatx_thermal.py)

Correlations for the exchanger, conduction-only topology optimization.
Flow is owned (#14). Intercooler LBM cell data is the validation set.

### Printability and export (checks/, threemf.py)

STL and 3MF meshes are the output. For FDM, the slicer already knows how to
grade infill and add walls; driving its modifiers from the stress field
(#3) gets a graded part with none of the meshing cost of a lattice, and
prints faster than a TPMS of the same stiffness on most FDM machines. For
CAD users the missing output is something editable (#17).

### Agent and MCP workflow (mcp_server.py, tasks.py, SKILL.md)

The agent writes a JSON study, starts a job, waits, reads a report. It never
sees the part, so it cannot notice what a person notices when zooming in
(#5). It also cannot cheaply ask "what if": every question is a full study.
A coarse preview mode (seconds, one fixed volume fraction, no confirm)
would let an agent iterate on the study itself before paying for the real
run; this pairs with the tiered evals (#6).

### Evals and development process (evals/, tests/)

The suite is 14 cases, all robot-arm by design, scored pass/fail, about two
hours on the cloud box at `--jobs 1`. A change is judged a few times a day
at best, and a fix can be tuned to these cases without anyone noticing (#6).
Pass/fail also hides progress: a case that goes from 2% to 15% lighter at
the same SF scores the same. Nothing in the suite is a physical measurement
(#4).

## Top new workstreams

Not covered by any running thread, in order:

1. **Stop paying mass for voxel conservatism** (#1). Confirm the final pick
   on the tet cross-check (or calibrate a per-part voxel/tet factor at the
   hotspots) and let the search step down to the real SF. Success: eval
   masses down 15%+ with every case's tet SF still at target.
2. **Slicer in the loop for FDM** (#2, #3). Run Orca or Prusa slicer
   headless on each outcome for print time, filament and support; report it,
   offer it as the objective; export stress-graded 3MF modifiers instead of
   meshed infill for FDM.
3. **Loads and design space from the mechanism** (#7, #8). Pose sweep from
   URDF to governing load cases with direction scatter; design space and
   keep-outs from the assembly and swept volumes. Move the robot-arm-specific
   logic into loadpath.
4. **A vision critic and faster evals** (#5, #6). Model review of interface
   close-ups as a metric; a 5-minute coarse tier; Pareto scoring; a
   generated case corpus.
5. **Physical calibration loop** (#4). Coupon generator, measurement
   format, ingest into material cards and #1's correction. Needs the maintainer's
   printer, so it should start with the yoke already being printed.
   Built (calibration.py, docs/CALIBRATION.md, examples/robot-arm/yoke_test.py);
   waiting on the prints and measurements.
