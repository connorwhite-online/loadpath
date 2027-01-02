# What is validated

Every number loadpath reports comes from a model. This page says how far
each model has been checked, and against what. Read it before you trust a
safety factor, a temperature or a warp prediction with something that
matters.

Each claim carries one of these labels, strongest first:

| Label | Meaning |
| --- | --- |
| **Tested** | Compared with a physical part or coupon that was printed and measured for this project. |
| **Matched published experiment** | A published physical test reproduced from its stated geometry and material, with nothing fitted to it; the error against the measurement is reported, good or bad. |
| **Measured data** | Compared with published measurements of a physical part (for example NIST AM-Bench). Says whether a parameter was fitted to the same data. |
| **Analytic** | Matches a closed-form answer (beam theory, Lamé, Poiseuille) in the test suite. |
| **Cross-checked** | Agrees with an independent solver run on the same problem (CalculiX, or loadpath's second, tetrahedral solver). |
| **Benchmarked** | Compared with published optimization codes on the same problem (top88, top3d, Sigmund's 99-line mechanism code). This measures the optimizer, not the physics. |
| **Simulation only** | No outside check. The number is what the model says. |

## Nothing is physically tested yet

No loadpath prediction has been compared with a part printed and measured
for this project (published tests of other people's prints are below, under
[Printed lattices against published tests](#printed-lattices-against-published-tests),
[Printed specimens against published tests](#printed-specimens-against-published-tests),
[Printed plates pulled through a pin](#printed-plates-pulled-through-a-pin)
and [Fatigue, creep and warp](#fatigue-creep-and-warp-against-published-tests)). A calibration kit is ready and waiting to be printed
([CALIBRATION.md](CALIBRATION.md)): stiffness and strength coupons along and
across layers, a gyroid-core beam, TPU creep and crush coupons, PETG warp
bars, and a bench test of the robot-arm wrist yoke with a predicted rotation per
kilogram. Until those numbers come back, treat every safety factor as an
estimate for comparing designs and catching undersized parts, not as a
certified strength.

## Structural analysis

| Claim | Label | Evidence |
| --- | --- | --- |
| Bending and pull are read inside the contact band | Analytic | Bars 2-10 mm thick loaded over their whole length or at the tip, held at the end, gripped, or glued on one face (6061, 54 readings at two grids and on tets): peak 0.80-1.30 of 6 M / b t^2 (tets 0.80-1.05), and 0.89-0.93 for a bar tilted 0-45 degrees to the grid, where the band used to leave a wholly loaded bar unread. (`sectionread.py`, `tests/test_sectionread.py`; 2026-12-26). |
| Bending is read right beside a bolted support | Analytic, elastic reference | A 6 mm 6061 plate on two bolts, loaded at its far edge, against 6 M / b t^2 on the net width at the bolts: held under washers 0.87 (voxel, 0.5 mm) and 0.90 (tets, 0.85 mm), held in the bores 1.06 and 0.93. Coarser meshes read lower (tets at 1.5 mm: 0.82 and 0.75). Since 2026-12-27 the tets read down the surface's own normal, PA12, 1.5 and 1.0 mm elements: held in the bores 1.07 and 1.00 (0.75 and 0.88 before, the directions leaning away from the bore), under washers 0.88 and 0.83. Rigid supports against bodies of the part's own material, same reading: bars 0.82 and 0.81 bent, 1.01 and 1.06 pulled; the plate 0.91 and 0.84-0.88 (2026-12-26). |
| Hex8 voxel FEA gives the right deflection | Analytic | Cantilever tip load within 3% and distributed load within 5% of Euler-Bernoulli (`tests/test_loadpath.py`). |
| Peak stress at a stress raiser | Analytic | Plate with a hole lands within about ±13% of Peterson's Kt; the reported safety factor carries a 1.15 allowance for this (`tests/test_loadpath.py`, `verify.STRESS_ALLOWANCE`). |
| Pressure loads | Analytic | Thick sphere reads 5-7% over Lamé's bore stress; thin closed cylinder 8-11% over hoop stress (`tests/test_pressure.py`). |
| Large deflection and buckling | Analytic | Tip-loaded cantilever against the elastica, column against Euler and its post-buckled shape (`tests/test_nonlinear.py`). |
| Contact and tendons in large deflection | Analytic | Tendon through guides curls a cantilever into the constant-curvature arc within 1%; a cantilever landing on a rigid roller, two fingers of one part pressed together (self contact), a ball driven into a cantilever and a cantilever pressed onto a frictionless floor through large deflection (elastica) within 3-5%; with Coulomb friction, drag = mu N within 1% on a rough floor and on the part itself, and the rough-floor elastica (mu 0.1) within 0.2% reaction, 1% friction (`tests/test_contact.py`, docs/MECHANISMS.md). |
| Contact with friction | CalculiX 2.21 | Same voxel meshes, C3D8I, NLGEOM, penalty contact with friction (`bench/contact_ccx.py`): see docs/MECHANISMS.md for the table. |
| Natural frequencies | Analytic | Cantilever f1 within 0.5% of Euler-Bernoulli, f2/f1 = 6.27 (`modal.py`, docs/IMPACT.md). |
| Pressure drop of a duct (`loadpath duct`) | Published coefficients | Turbulent 90-degree bends within 10% of Miller's chart (R/D 1.5 to 5); laminar ducts within 15% of loadpath's own solver, Re 50 to 400. No turbulent duct solved, none measured (`tests/test_duct.py`, docs/DUCTS.md). |
| Thermal conduction and expansion | Analytic | Conduction exact to solver tolerance; bimetal curvature within 2.5% of Timoshenko (`tests/test_thermal.py`). |
| The delivered part's safety factor | Cross-checked | Every safety-factor search confirms its pick on a tetrahedral (P2) mesh of the delivered STL. On the same tet mesh, CalculiX and loadpath's native P2 solver agree within 0.1% on the governing peak, and to 3-4 digits for layered (anisotropic) studies. The voxel check reads 24-49% higher peak stress than the tet check on the motor mount and bell crank, so voxel-only numbers err safe. The tet mesh (isosurface stuffing) is deterministic: the same part reads the same every run. |
| The tet safety factor holds as the elements shrink | Convergence | Delivered parts at 1.5, 1.0 and 0.75 mm elements (PA12, stress averaged over 0.86 mm): wrist yoke 2.28, 2.58, 2.54; truss beam 1.21, 1.39, 1.37; another whose first mesh read a false peak 0.29, 0.90, 0.91; motor mount 7.81, 7.11 (1.5 and 1.0); printed hook 2.64, 2.61; bell crank 4.25, 4.26 (1.25 and 0.84). One had not settled: the calibration wrist yoke, 2.10, 2.35, 2.20, at the edge of a support's band. So a part within 1.4 times its goal is read again until it settles to 5%, and one that does not is counted lower and says so (`crosscheck.settle`, `tests/test_seat_refine.py`; 2026-12-27). Refining only near the governing spots saved nothing: the beam's took 169k elements against 160k for 1.0 mm throughout. The band beside contacts is one thinnest member wide whatever the element (the turret's two-element band moved its factor from 2.66 to 2.18 on its own; held at 3 mm it read 2.66 and 2.65); inside it the section's pull and bending are still read. |
| Strength at a pinned or bolted hole (a bearing load through a pin or shaft) | Matched published experiment | 16 published tests of printed PLA and ABS plates pulled through a steel pin: the first-failure reading is under the measured break on all 16, 0.53-1.00x on the voxel check today (five rows set a constant; 0.28-0.76x before 2026-12-01) and 0.21-0.82x on the tet check as saved in November, read at the hole's side (where the net-tension specimens broke) or on the face the pin bears on. Before 2026-11-25 the stress at the bore was left out of the reading, and on four specimens that read 1.29-1.42x the measured break: unsafe ([below](#printed-plates-pulled-through-a-pin)). |
| Strength at a notch in a printed plate | Matched published experiment | 12 shapes, solid PLA (Ahmed and Susmel 2018). In tension the predicted break is 0.79-0.90x the measured one on the five shapes that did not set the 4.6 mm reading length; the one that did reads 0.47x, on a false layer-bond peak where the check's grid cannot resolve its 1 mm slot. In bending 0.52-0.57x on six ([below](#printed-specimens-against-published-tests)). |
| Bending of printed bars | Matched published experiment | 22 flexural tests of printed PLA, ABS, PET and PETG bars, solid, given the same print's tensile strength: strength 0.32-0.90x the measured, never over; modulus 0.85-1.50x ([below](#printed-specimens-against-published-tests)). |
| Layered (printed) stiffness and layer bond in tension | Matched published experiment, **two unsafe** | 11 bars pulled across their layers, read with the cards' layer-bond strength: 0.45-1.16x the measured strength. BASF's ABS (1.14x) and recycled PET (1.16x) broke below the prediction. Modulus across layers 0.88-1.14x. Interlayer shear is not checked separately and has no published match here ([below](#printed-specimens-against-published-tests)). |
| Buckling of a slender printed strut | Matched published experiment, perfect-part load | Five bowed struts (Harvey, Virgin and Tehrani): 0.92-1.09x the measured load. The factor is a perfect part's, so real ones can fall a little under it ([below](#printed-specimens-against-published-tests)). |
| Buckling of a thin printed wall | Matched published experiment, **one unsafe** | Three square tubes with a 1.24 mm wall (Baranovskyi et al. 2025), with the cards' stiffness since the paper gives none: 0.66x, 0.96x and 1.62x the measured load. Until 2026-12-31 the check rounded a thin wall up to its grid's cells and read 0.96x, 1.39x and 2.35x. Now 1-12% over the plate formula ([below](#printed-specimens-against-published-tests)). |
| Material cards | Measured data (datasheets) | Every value cites its datasheet (`loadpath materials`). Datasheet values describe the manufacturer's test bars, not your printer. |
| Snap fits and living hinges by strain | Simulation only, cross-checked solver | Cantilever, annular, torsion and web formulas match the handbook's worked examples or textbook shell and bar theory, and loadpath's large-deflection solver within 5% (a barbed hook on its block within 10%) (`tests/test_snapfit.py`). No printed snap has been measured. |
| Fatigue of printed plastics | Matched published experiment | Stress promised over stress measured at the same life ([below](#fatigue-creep-and-warp-against-published-tests)). Not fitted: PLA 0.20-0.30, ABS 0.25-0.47, ASA 0.29-0.58, PC-ABS 0.51-0.70, printed nylon 0.34-0.84, sintered PA12 0.34-0.88 at 20 C and 0.75-1.12 at 40 C. **PC has a curve fitted to its only open test and nothing to check it on.** Load across the layers is untested. |
| Creep of printed plastics | Matched published experiment; **reads low** in the first hours for PLA and ABS | Sintered PA12, fitted to one paper, reads 1.11-1.22 of another paper's strain after 1000 h and 0.83-1.11 after 1 and 10 h. Tough PLA's creep after 1 h reads 0.18-0.22; PETG 1.8-2.8x at half its strength (safe) but 0.6x at 70% along the load. |

## Topology optimization

| Claim | Label | Evidence |
| --- | --- | --- |
| The optimizer finds near-optimal layouts | Benchmarked | At equal material, 3-5% less stiff than top88 on the 2D MBB beam and L-bracket, 1.2% less stiff than top3d on its 3D cantilever, and stiffer than top3d's thresholded design on a 3D bridge. Most of the 2D gap is the cost of the minimum-member rule. The references are NumPy ports of the published MATLAB codes, not the originals ([case study](case-studies/benchmarks.md)). |
| Compliant mechanisms | Benchmarked | Within 1-2% of a port of Sigmund's 99-line mechanism code on the force inverter and gripper ([MECHANISMS.md](MECHANISMS.md)). |
| GE bracket challenge: 370 g at SF 1.06 | Simulation only | Level with the winning entries' ~80% reduction, but on an approximate, roomier envelope and checked only by loadpath's own analysis ([BENCHMARKS.md](BENCHMARKS.md)). |
| Eval and robot-arm part masses and safety factors | Simulation only, cross-checked solver | The numbers are model predictions under the stated loads. The solver behind them is cross-checked as above; the loads, material values and print quality are not ([eval case study](case-studies/evals.md), [the robot arm](case-studies/robot-arm.md)). |
| Run-to-run reproducibility | Measured on the model | Mass at the target safety factor moves 3.5-7% when the search starts from a different fraction, and 5% (median) when the grid pitch changes by 3%. Mass differences under about 5% are noise. |

## Fields, lattices and meshing

| Claim | Label | Evidence |
| --- | --- | --- |
| Lattice stiffness and strength fits | Simulation only | Unit-cell FEA (strut and TPMS cells) fitted by power laws. A coarse homogenization lands within 15% of the fits (`tests/test_loadpath.py`). Not tested; the gyroid-core coupon is in the calibration kit. |
| Homogenized lattice parts | Cross-checked (against resolved geometry) | A skin-and-gyroid bar and an octet bar analysed homogenized and fully resolved (`docs/fields.md`). Thin solid walls read about 3% stiffer homogenized. |
| Anisotropic lattice tensors (stiffness and directional wall stress) | Cross-checked (against resolved geometry and CalculiX) | Eleven bars and beams of cubic, BCCz, octet and gyroid cells, straight and turned 45 degrees, with and without a skin, analysed homogenized and resolved on 0.15-0.25 mm voxels; CalculiX C3D8I on the same voxels agrees with the resolved solve to 1e-8. Skinned: stiffness within 5%, peak stress 1.07-1.89x with the skin-junction factor (1.25x where lattice meets skin, fitted to the tall BCC beam). Stretched (aspect) cells, three skinned beams: stiffness within 2%, peak stress 1.01-1.55x, except one pull reading 0.88x at the edge of a 6 mm contact band by the loaded block. Skinless lattices need the free-surface knockdown and one case (turned cubic in twist) still reads 0.64x ([fields.md](fields.md#lattices-are-read-anisotropic), `bench/lattice_aniso_validate.py`). Not tested on prints. |
| Lattice orientation optimization (`orient`, `loadpath lattice-orient`) | Cross-checked (against resolved geometry): **gains refuted without a skin** | Homogenized, skinless lattice bars read 7-23% lighter turned (`bench/lattice_orient_mass.py`). At full resolution (0.15 mm voxels, `bench/lattice_orient_confirm.py`) every one reverses: at its thinner wall the turned bar's peak is 3.2x (BCCz, claimed -23%), 2.2x (cubic in twist, -15%) and 1.3x (octet pull, -7%) the as-laid bar's; the skinless BCCz L-bracket (`bench/lattice_zones_mass.py`, claimed -41% at equal SF, -51% at equal stiffness) comes out 1.97x the peak and 2.26x the compliance (0.2 mm). Cause: the free-surface knockdown reads square-cut cells at a bare face 1.5-2.8x conservative on the peak and bias-cut (turned) cells 0.8-1.1x, so the comparison favours turning. So the optimizers (`lattice-orient`, zones, `lattice-grade --orient`) keep bare-faced cells as laid by default and report `guard`; `--confirm resolved` checks a turn at full resolution (`resolved.resolved_check`) and keeps it only if it holds. One turn has held: a graded skinless cubic deep beam turned 45 degrees, within 4% of resolved (`bench/results/lattice-seams-deep-beam.json`). The bare-face knockdown now follows the cut angle per cell family (`homogenized.FACE_CUT`, fitted on 18 resolved skinless designs, worst peak under-read 0.31x to 0.91x); re-optimized on it, an octet bar's turn (-5%) held at full resolution (peak 0.91x as laid) and the guard is lifted for octet only, while a BCCz L-bracket's (-40%) was again refuted (3.4x weaker). Under a skin the optimizer leaves the cells as laid anyway. |
| Lattice wall grading (`loadpath lattice-grade`, density grid) | Simulation only | Fully stressed sizing to a target SF on the homogenized check: 25% (L-bracket) and 10% (deep beam) lighter than a uniform 2 mm wall under a 1 mm skin; 17-48% skinless (`bench/lattice_grade_mass.py`). Resolved check (0.2 mm voxels) of the graded skinned deep beam: compliance 2-6% above the homogenized reading, peak 12.5 MPa against 18.8-22.0 (conservative); the skinless rows are unconfirmed (see orientation row). Sizing-grid dependence: 8k-cell sizing read SF 0.161 on 8k cells, 0.144 on 30k. |
| Printed lattice stiffness (33 published compression tests) | Matched published experiment (fitted, held out) | Read as designed, the homogenized check is 0.8-4.4x as stiff as the prints (median error 1.85x). The as-printed factor (`lattice_print.py`, default whenever the study names a process) is fitted to the same 33 tests by process group, strut or sheet, and density; held out one specimen at a time the median error is 1.24x (worst 2.05x), and with a whole paper held out its specimens read a median 0.86-1.24x of the measurement ([below](#as-printed-lattice-stiffness)). |
| Printed lattice strength (first yield) | Matched published experiment (fitted; **the rule fails with either key paper held out**) | With the as-printed factor (held out) the first-yield reading is under the measured first peak, plateau or yield on all 33 specimens (0.14-0.93x). Read as designed, FDM PLA Schwarz P is over (1.34x) and two sintered octets sit at 1.05x and 1.00x. How much of a print's extra strain counts as wall stress is chosen on these tests, and each family's choice rests on one paper: without it, those same specimens read over ([below](#strength-of-printed-lattices)). |
| Lattice wall and strut buckling | Analytic (unit cell), not tested | Periodic unit-cell eigenvalue buckling (`lattice_buckling.py`): a simple cubic strut cell reads Euler's clamped column within 2% on one cell and the pinned column on a 2-cell block. The homogenized check compares each lattice cell's largest compressive macro stress with half its walls' perfect buckling stress at the as-printed stiffness. On all 33 tests it reads at least 1.1x above first yield (perfect TPMS sheets at rho 0.15-0.3 buckle at 1.5-8x the solid's yield strain), so the knockdown of one half is a margin, not a fit. |
| Lattice crush and impact | Simulation only | Elastic-compensation collapse of a unit cell, fitted within 6% of its own solves (`impact.CRUSH_DATA`); Gibson-Ashby densification. Not tested. |
| Exact bores and interfaces | Analytic | Keep-outs and preserved shapes are cut with exact mesh booleans; intrusion and loss are measured on every delivered part and are zero to rounding. |

## Printed lattices against published tests

Three published studies give everything needed to rebuild their specimens:
cell type and size, wall or strut, specimen size, the printed material's
properties, and the measured modulus and strength of each lattice. Each
specimen is a cube of lattice, cut open at its sides, compressed between
flat platens along the build axis. `bench/published_experiments.py`
rebuilds every one as a field graph (lattice in the cube, 2 mm platens
bonded top and bottom, the top one held sideways and pushed down) and reads
it three ways: the periodic unit-cell tables, the homogenized check of the
specimen (what an agent gets for a lattice part), and a resolved voxel
solve of the designed geometry (0.2 mm voxels, 0.3-2 million cells, matrix-free multigrid).
Refining the resolved grid to 0.15 mm moves the gyroid specimen's modulus 0.1% and a 1 mm-strut diamond lattice's 8% (softer; first yield 13% lower), so the 0.2 mm strut readings carry about that much grid error. The table below fits nothing to these data; the as-printed factor fitted to them afterwards, and held out, is [its own section](#as-printed-lattice-stiffness). The data and their sources are in
`loadpath/data/published_experiments.json`, the results in
`bench/results/published-experiments.json`, and the documented bands are
pinned by `tests/test_published_experiments.py`.

| Source | Specimens | Homogenized modulus / measured | Resolved modulus / measured | Homogenized first yield / measured strength |
| --- | --- | --- | --- | --- |
| Shevchenko et al. 2023, SLS PA12 ([doi](https://doi.org/10.1021/acsomega.3c01631)) | Schwarz P, diamond, gyroid sheets; 10 mm cells, 0.8 mm walls, 30 mm cubes | 0.78, 1.69, 1.45 | 0.72, 1.90, 1.51 | 0.63-0.92 of first peak |
| same, FDM PLA | same | 1.85, 1.92, 1.84 | 1.72, 2.17, 1.91 | 0.74, 0.83, **1.34** (Schwarz P) |
| same, LCD resin | same | 1.59, 1.60, 1.50 | 1.48, 1.80, 1.55 | 0.70-0.92 |
| Guerra Silva et al. 2021, FDM ABS ([doi](https://doi.org/10.3390/ma14061462)) | 8 Kelvin and diamond strut lattices; 5 and 7 mm cells, 1.0 and 1.5 mm struts, 35 mm cubes | 1.81-4.43 (median 3.12) | 1.68-4.60 (median 3.11) | 0.19-0.47 of plateau |
| same, FDM PC | same 8 geometries | 1.47-3.99 (median 2.40) | 1.28-3.90 (median 2.48) | 0.35-0.85 of plateau |
| Abou-Ali et al. 2022, SLS PA11 ([doi](https://doi.org/10.3390/polym14214583)) | gyroid and diamond sheets, octet and Kelvin struts; 8 mm cells, 40 mm cubes | sheets 0.83-1.27, struts 1.43-2.91 | sheets 0.87-1.36, struts 1.49-2.88 | 0.48-**1.05** of yield (both octets just over) |

What this shows, and what it does not:

- **loadpath agrees with itself on these shapes.** The homogenized check
  reads 0.89-1.16x the resolved solve's modulus on all 33 specimens, 6% off
  at the median (12% before a bare face was read by the angle it is cut at,
  `homogenized.FACE_CUT`), so the error
  against the tests is not the homogenization.
- **The prints are softer than their design.** Even the resolved designed
  geometry reads 1.25-4.6x stiffer than the measurement on 29 of 33 specimens. The paper's
  material card is part of it for the FDM struts (datasheet modulus of
  injection-moulded filament, not printed struts); so are struts and walls
  thinner and rougher than drawn, layer bonding, and modulus taken from
  crosshead travel without an extensometer, which reads low. Shevchenko et al.
  measured their solid modulus in compression in the same lab, which
  cancels some of the test bias, and still see 1.5-2.2x on diamond and
  gyroid. A thin-feature effect is documented
  elsewhere: Cobian et al. 2024 (PA12 PBF, [data](https://zenodo.org/records/13747315))
  measured single struts of 0.5 mm reaching 20-50% of the 1.5 mm struts'
  tensile strength.
- **What to do with it.** The homogenized check now reads the print, not
  the design, whenever the study names a process (next section). Without a
  process it reads the designed geometry and says so (`latticePrint`).
- **Strength erred safe, with one class of miss.** Read as designed, the
  linear first-yield reading was a lower bound on the measured first peak or
  plateau on 30 of 33 specimens. The large exception was Schwarz P in FDM
  PLA, 1.34x (the two SLS octets read 1.05x and 1.00x). It is not wall buckling: a perfect Schwarz P cell at that density
  buckles under compression along z at about 5x its yield strain (`lattice_buckling.py`). The PLA
  print is simply 2.4x softer than the same geometry in SLS PA12, and it
  failed at the same strain. Reading wall stress from the as-printed strain
  fixes it (next section). Resolved first yield is also over the
  measurement on a few strut lattices (octet SLS 1.09-1.15x, thin PC
  diamond 1.24x), so its tighter reading is not a safe substitute.
- **Limits of the data.** Abou-Ali et al. published power-law fits over
  measured density rather than per-specimen values, and their sheets
  weighed 1.4-2.9x the design (powder sintered onto the surface); loadpath
  models the designed walls. Guerra Silva et al. list datasheet properties
  for ABS and PC. None of the papers state where the lattice phase sits at
  the cut faces. No study here tested a part loaded in bending, a skinned
  lattice, or a topology-optimized part.

### As-printed lattice stiffness

`loadpath/lattice_print.py` turns the gap above into a factor the
homogenized check applies to the lattice's stiffness:

    k = 1 / exp(a_process + b [strut cell] + c ln(rho / 0.2)),  capped at 1

fitted by least squares on the log of designed over measured modulus of all
33 specimens (`bench/lattice_print_fit.py`, results in
`bench/results/lattice-print-fit.json`):

| Term | Designed over printed | Fitted on |
| --- | --- | --- |
| FDM | 1.68x | Shevchenko 2023 PLA sheets, Guerra Silva 2021 ABS and PC struts |
| SLS (MJF read the same; no MJF lattice tests found) | 1.19x | Shevchenko 2023 PA12 sheets, Abou-Ali 2022 PA11 sheets and struts |
| Resin (LCD tested; SLA and DLP read the same) | 1.48x | Shevchenko 2023 LCD sheets |
| Strut cells | x1.59 | both strut papers |
| Density | x1.33 per e-fold of rho / 0.2 (rho clipped to the tested 0.1-0.4) | all |

So an FDM gyroid at rho 0.2 is read at 0.60 of its designed stiffness, an
FDM Kelvin lattice at 0.38, an SLS gyroid at 0.84. The density term says the
prints stiffen more slowly with density than the design; the papers' denser
lattices are the most over-read. Terms per cell type (Schwarz P, Kelvin,
octet) did not improve the held-out error and are left out.

| | Modulus over measured (median, range) | Median error | Worst |
| --- | --- | --- | --- |
| Designed geometry | 1.85, 0.78-4.43 | 1.85x | 4.43x |
| As printed, fitted on all 33 | 0.99, 0.64-1.83 | 1.21x | 1.83x |
| As printed, each specimen held out | 0.99, 0.61-2.05 | 1.24x | 2.05x |
| Abou-Ali 2022 held out | 1.00, 0.79-1.58 | | |
| Guerra Silva 2021 held out | 0.86, 0.57-1.79 | | |
| Shevchenko 2023 held out (its resin keeps no process term) | 1.24, 0.70-1.59 | | |

The held-out homogenized checks themselves (`bench/published_experiments.py`,
`asPrinted` rows: the specimen re-checked with the factor fitted without it)
give the same: modulus a median 1.00x of the measurement (0.61-2.06x, median error
1.23x), first yield 0.14-0.93x of the measured strength, and the buckling
check's stress 1.1x or more above first yield on every specimen, so it
never governs on these tests.

#### Strength of printed lattices

A softer print can mean two things for its walls' stress. If the walls are
thinner or defective, each carries more stress than the design says at the
same load, and the right reading is the strain the softer lattice takes
(a pure lattice then reads first yield k times lower). If the softness is in
the joints, layer bonds or the test, the walls carry the stress the design
says. `lattice_print.STRAIN_SHARE` picks per cell family, as the least
share of the strain reading that keeps every specimen's first-yield reading
at or under 0.95 of its measured strength (k held out), and each choice is
held out a paper at a time (`bench/lattice_print_fit.py`, `strainShare` in
its results):

| Family | Shipped | All data chooses | One paper held out: share chosen by the others, what the held-out paper reads |
| --- | --- | --- | --- |
| Strut | 0.3 | 0.3 | Abou-Ali out: 0, and its octets read 1.05x and 1.00x (just unsafe). Guerra Silva out: 0.3, reads 0.14-0.66x |
| Sheet | strain (1) | 0.8 | Abou-Ali out: 0.8, reads 0.45-0.75x. Shevchenko out: 0, and its PLA Schwarz P reads 1.34x (unsafe) |

Neither family passes the paper-out test. For struts only the two SLS PA11
octets ask for any strain reading: on stress alone they read 1.05x and
1.00x of their measured yield, at a share of 0.3 they read 0.93x and 0.85x.
Their resolved solve reads 1.09-1.15x, so the prints are weaker than their
design and no better homogenization would fix it (and do not swap in a
resolved first yield there). The price is on the FDM struts, which were safe
already: 0.14-0.67x of their measured plateau, up to a quarter lower than on
stress alone. For sheets only Shevchenko's PLA Schwarz P asks for the strain
reading, so the sheet rule rests on that paper and on the physical reading
(the PLA print was 2.4x softer than the same geometry in SLS PA12 and
failed at the same strain). Sheets ship the full strain reading rather than
the 0.8 the data would allow, so that one specimen reads 0.85x.
All 33 together, in the re-run checks: sheets 0.38-0.85x, struts 0.14-0.93x.

The fit and these shares were made again on 2026-12-31. The bare-face model
had changed (`homogenized.FACE_CUT`) after the first fit, the lattices read 7
to 14% stiffer, and the old factor no longer matched them: two octets read
over their yield with nothing to say so. `tests/test_lattice_print.py` now
re-reads one saved specimen of each cell family, so a change to the lattice
model fails there until `bench/published_experiments.py` and
`bench/lattice_print_fit.py` are run again.

What the factor is not: a property of your printer. It is the average of
three labs' prints, testing and material cards, with about 1.2x scatter
either way after the fit (2x at worst). For a lattice part that matters,
print the gyroid coupon in the calibration kit: a calibrated card's
measured `lattice.stiffnessFactor` replaces the fit
([CALIBRATION.md](CALIBRATION.md)), and so does a study's
`process.latticeStiffness` (a number, or `"designed"`). lpbf, jetting and
volumetric have no printed-lattice tests here and read as designed, with a
warning.

No open dataset was found with both the geometry of a printed
topology-optimized part and its measured stiffness or strength; published
bracket tests give neither the STL nor enough to rebuild it. The robot-arm wrist
yoke bench test in the calibration kit remains the planned check for a
printed optimized part.

## Printed specimens against published tests

Checked 2026-12-31 with `python -m loadpath.evals.published.run structural`:
twelve datasets, 102 specimens. Each JSON file in
`loadpath/evals/published/structural/` holds a paper's or data sheet's
geometry, material and measurements, what had to be assumed and which rows
were left out; the readings are in `loadpath/evals/published/results/`.
Every specimen goes through the check `loadpath verify` runs, at its default
grid. Predicted over measured, so above 1 is the unsafe side for a strength
or a buckling load. The reported safety factor holds back a further 1.15,
which is not counted here. Nothing was fitted to the test rows. A row that set a constant of loadpath's
(one notch, five pin plates) is calibration and counted apart. Each lattice
is read with the as-printed stiffness factor fitted without it.

| Dataset | Tests | Median | Range | Unsafe |
| --- | --- | --- | --- | --- |
| Notched PLA plates, breaking load ([Ahmed and Susmel 2018](https://eprints.whiterose.ac.uk/id/eprint/123322)) | 11, and 1 calibration | 0.57 | 0.52-0.90 | 0 |
| Bars in bending, strength ([BASF Ultrafuse](https://www.farnell.com/datasheets/2913587.pdf) and UltiMaker data sheets) | 17 | 0.56 | 0.32-0.66 | 0 |
| The same bars, modulus | 17 | 0.99 | 0.85-1.50 | |
| PLA bars in bending at five nozzle temperatures, strength ([Rivera-López et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11243908/)) | 5 | 0.83 | 0.71-0.90 | 0 |
| The same bars, modulus | 5 | 1.32 | 1.23-1.48 | |
| Bars pulled across layers, strength (data sheets) | 6 | 0.95 | 0.58-1.16 | 2 |
| The same bars, modulus | 6 | 0.98 | 0.88-1.14 | |
| PLA pulled across layers at five nozzle temperatures, strength (Rivera-López et al. 2024) | 5 | 0.49 | 0.45-0.86 | 0 |
| The same bars, modulus | 5 | 0.92 | 0.88-1.05 | |
| Bowed struts, buckling load ([Harvey, Virgin and Tehrani](https://par.nsf.gov/servlets/purl/10108017)) | 5 | 1.02 | 0.92-1.09 | 3 |
| PLA strips pulled through a pin, breaking load ([Hertel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11595828/)) | 6, and 2 calibration | 0.73 | 0.64-0.99 | 0 |
| PLA and ABS plates pulled through a pin, breaking load ([Khosravani et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10097255/)) | 5, and 3 calibration | 0.59 | 0.53-0.93 | 0 |
| Sheet lattices squeezed, strength ([Shevchenko et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10398688/)) | 9 | 0.52 | 0.38-0.85 | 0 |
| The same lattices, modulus | 9 | 1.05 | 0.64-1.29 | |
| Strut lattices squeezed, strength ([Guerra Silva et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8002545/)) | 16 | 0.30 | 0.14-0.67 | 0 |
| The same lattices, modulus | 16 | 0.94 | 0.61-2.06 | |
| Sintered lattices squeezed, strength ([Abou-Ali et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9658147/)) | 8 | 0.66 | 0.45-0.93 | 0 |
| The same lattices, modulus | 8 | 1.00 | 0.75-1.60 | |
| Square tubes, wall buckling load ([Baranovskyi et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12297988/)) | 3 | 0.96 | 0.66-1.62 | 1 |

What the misses say:

- **The layer bond is one number per polymer, and real prints straddle it.**
  The cards' value is 1.14x and 1.16x what BASF measured on ABS and recycled
  PET, and half of what Rivera-López's PLA reached from 220 °C up. A study
  that matters should state its own measured `interlayer`.
- **A buckling factor is a perfect part's, and a thin wall falls short of it.**
  The PLA tube buckled at 1175 N and reads 1906 N. The check itself is not
  what is off: it reads 1712 N on a finer grid (63,000 cells) and the plate
  formula gives 1697 N. The paper gives no modulus, so the cards' was used,
  and a printed wall starts out less than flat. The three slender struts over
  1 are 2-9% over. The study's `safetyFactor` is the margin that has to cover
  this; ask 2 or more of a thin wall in compression.
- **What was wrong before 2026-12-31.** The check rounded walls to whole
  cells of its grid, and a plate's buckling load goes with its thickness
  cubed, so a wall thinner than a cell read up to several times too high (the
  PLA tube 2.35x). Thicker parts were off by less, either way: a 12 mm plate
  on 1.6 mm cells read 3.46 and reads 2.73. Cells now carry the share of them the part fills. A wall
  that crosses the grid at an angle still reads stiff on few cells (2.2x at
  45 degrees, one cell thick), so `bucklingFactor` takes off the most the
  grid can add where the part buckles, reads again on a finer grid when that
  decides, and says so when even that grid cannot tell. Buckling factors
  published from earlier runs (the 6.7 in [ENCLOSURE.md](ENCLOSURE.md) among
  them) were read the old way and need a new run before anyone relies on them.
- **A slot about as wide as a grid cell or two can read a false layer-bond
  peak.** The 0.5 mm-root notch is a 1 mm slot on a 0.65 mm grid. The check
  reports 12.4 MPa of layer tension on the slot's free side, 3 mm from the
  root, where there should be almost none. On a 0.455 mm grid that falls to
  4.7 MPa, the root governs, and the plate reads 0.93x instead of 0.47x.
- **Bending is read at first yield of the outer fibre.** Bars and notched
  plates in bending carry on past it, and the check gives no credit for that,
  so it is low by up to a factor of three. BASF's PLA has a flexural
  strength of 98 MPa beside the 34.7 MPa tensile one the study is given.
- **Rivera-López's bars are softer in bending than in tension.** The paper's
  own flexural modulus is about 30% under its tensile one, which is the 1.32x.

Not covered: interlayer shear, infill below 100%, creep and temperature.

## Printed plates pulled through a pin

A pin or a bolt in a hole is where most printed brackets and lugs break,
and the published tests of it give everything needed to rebuild them: the
plate, the hole, where it sits, the print and the load at which it broke.
`bench/published_joints.py` rebuilds each specimen as a plate with its hole
(an STL, as an agent would hand to `loadpath verify`), held over its grip and
pulled through the hole by a steel pin (`"distribution": "bearing"`, which
the checks solve as a rigid pin that only pushes, `insert.py`), and reads
the load at which the check's stress reaches the strength: 1 kN x strength /
peak, without the 1.15 allowance the reported safety factor adds. The checks
are linear and judge first failure, so a reading under the measured break is
the safe side. Nothing is fitted to these data. Specimens and sources are in
`loadpath/data/published_joints.json`, the readings in
`bench/results/published-joints.json`.

| Source | Specimens | Material | Voxel check / measured | Tet check / measured | As read before 2026-11-25 / measured |
| --- | --- | --- | --- | --- | --- |
| Hertel, Kwon & Sachau 2024, FDM PLA ([doi](https://doi.org/10.3390/ma17225394)) | 140 x 20 x 2 mm strips, 6.35 mm hole for a 6 mm pin at 70, 45, 32.5 and 12.5 mm from the end; lines along the load (0), +-45 and across (90) | measured in the same lab: E 2919 MPa, strength 44 MPa | 0: 0.35-0.39, and 0.56 at 12.5 mm (bearing). +-45: 0.43. 90: 0.73-0.76 | 0: 0.39-0.43, 0.59. +-45: 0.47. 90: 0.78-0.82 | 0: 0.60-0.70, 0.98. +-45: 0.77-0.81. 90: 0.94-0.98 (was 1.29-1.42; the 90 rows set `rasterAcross`) |
| Khosravani et al. 2023, FDM PLA and ABS ([doi](https://doi.org/10.3390/polym15071660)) | ASTM D5961 double-shear plates, 36 x 5 mm, hole 18 mm from the end, D = 12, 6, 4, 3 mm | loadpath's cards (the paper's coupon values are only plotted) | PLA 0.46-0.56, ABS 0.28-0.36 | PLA 0.34-0.59, ABS 0.21-0.38 | PLA 0.81-0.91, ABS 0.49-0.58 |

What this shows, and what it does not:

- **The bore was not read, and that was unsafe.** Every check leaves out
  the stress within a band round the region a load is applied over, because
  an idealized load (a force spread evenly over a face) puts a peak there
  that belongs to the idealization, not to the part. A pin's load was
  treated the same way, so the hole's sides, where a pin-loaded plate breaks
  in net tension, were never judged: the reading came from the edge of the
  band, 2 mm out. On the strips printed with their lines across the load
  (weak between lines, which loadpath's in-plane-isotropic card does not
  know), that read 1.29-1.42x the measured break. The pin's contact is
  solved (a rigid pin that only pushes, `insert.py`), so the stress at the
  bore is the part's: the checks now read it whenever the pin carries a
  case's whole load (`BoundaryConditions.case_ring_nodes`; a thrust on a
  shoulder or a moment on the bore keeps the band). The voxel check's peak
  sits at the hole's side, where the strips broke; the tet check's on the
  wide strips is on the face the pin bears on, within 10% of the same load.
  Reading the bore also showed the voxel check's cut-cell grid giving a
  node just outside a face a whole node's share of a load on half a cell
  of material: a caster fork's axle-bore rim read 18.9 MPa at one grid
  pitch against 5-8 at others and 6.1 on tets. Loads are now shared by the
  material each node stands for (5.2-5.9 MPa on every pitch).
- **It errs safe, by less since 2026-12-01.** The checks used PA 12's
  0.86 mm averaging length for PLA, and read the strips 0.34-0.43x the
  break: they broke at a net-section stress (48.6 MPa) above the plain
  strength (44 MPa), printed PLA barely feels a hole. Ahmed & Susmel (2018)
  measured PLA's critical distance at 4.6 mm, Ng & Susmel (2020) ABS's at
  4.1 mm. Both are now used (`failure.FRACTURE_LENGTH`, `reading.py`; PETG
  assumed 4.1) over a kernel whose reach along each direction is 4/9 of the
  section's chord there, so a thin wall in bending is still read at its
  surface, and over no more than the pin's radius on the half the pin bears
  on (a plain 4.6 mm ball read the 3-6 mm bearing plates at 1.5-1.7x:
  unsafe). Voxel check over measured now: Hertel lines along the load
  0.67-0.70 (0.99 at 12.5 mm, bearing), +-45 0.77-0.81, Khosravani PLA
  0.83-1.00, ABS 0.53-0.61. Tet check, Hertel 70 mm: 0.73 (was 0.39).
  Lines across the load (Hertel 90) read 1.30-1.42x (unsafe) until the
  process could say which way its lines run: `process.rasterDirection`
  with `rasterAcross`, the strength across the lines over along them (default
  `failure.RASTER_ACROSS` 0.7), reads the tension normal to the lines (over
  the same long distance) against that strength. The 0.7 is fitted to these
  two rows alone (they need 0.71 and 0.77; it is rounded down), so they are
  calibration and not a test: they now read 0.94-0.98. The along-load rows
  are unchanged (0.67-0.70, 0.99 at 12.5 mm). Perimeters are not modelled:
  the check applies it to the whole part, which is safe for a part printed
  with walls and exact for these strips, which have none. A +-45 raster
  (no `rasterDirection`) reads as before.
- **Bearing failure is read as first yield.** The double-shear plates broke
  at a bearing stress (load over D x thickness) of 107-189 MPa, two to
  six times the plastic's tensile strength: the fixture's plates clamp the
  hole, and crushing under a pin is contained. The check reads first yield
  under the pin (0.28-0.56x the break) and does not model crushing.
- **Limits of the data.** The raster direction is one number fitted on
  Hertel's 90 rows (no other published rows to hold it out against); the tet
  cross-check does not read it yet. Hertel's
  strength is from coupons whose raster is not stated; Khosravani's
  materials are loadpath's datasheet cards, not their prints. Hertel's pin
  had 0.35 mm clearance, which narrows the contact; loadpath's pin fits.
  Neither paper measured the plate's stiffness with an extensometer, so no
  stiffness is compared. No published test of a printed topology-optimized
  bracket with its geometry and a measured stiffness or failure load was
  found (the ones found print an optimizer's output without publishing it,
  or test resin, or low infill).

## Flow and heat

| Claim | Label | Evidence |
| --- | --- | --- |
| Lattice-Boltzmann flow | Analytic | Plane Poiseuille friction exact (fRe 96.0); channel Nusselt 8.26-8.34 against 8.235; voxel pipe pressure gradient within 0.6% of Hagen-Poiseuille (`tests/test_flow.py`). |
| Reattachment behind a backward-facing step (laminar) | Matched published experiment | Armaly et al. 1983, Re 122 to 410: 0.99 to 1.05x the measured length. Above Re 400 the real flow is three-dimensional; those points are not run. |
| Sphere and cylinder drag, Re 20 to 200 | Matched published experiment | Sphere (Roos and Willmarth 1971) at Re 20, 100, 200: 0.96, 1.02, 1.08x the measured drag. Cylinder (Tritton 1959) at Re 20, 42, 97: 0.97, 0.93, 1.06x, inside the measurements' own 6 to 10% scatter. |
| Louvred radiator fin, friction and heat transfer | Matched published experiment, a miss | Achaichia and Cowell 1988, one fin at Re 200, 400, 1,000, as a plane section between tubes: friction 0.63, 0.77, 0.81x and heat transfer coefficient **1.72, 1.34, 1.18x** (the heat carried 1.03, 1.04, 1.06x, the air leaving nearly as hot as the fin). Two solvers agree within 5%, one fin thickness on two grids within 3%, and wall and inlet conditions move it 2%, so none of those is the cause. The missing third dimension is the largest one found: with the tube wall, the louvres' closed ends and the copper's conduction in (one coarse run each at Re 400 and 1,000) heat transfer falls 14%, which would leave about 1.15 and 1.01x. Re 200 was not run that way. A report warns when louvres or thin interrupted fins are a tenth of the surface. |
| Plate-fin heat sink in a duct | Matched published experiment, pressure drop misses | Jonsson and Moshfegh's sink at 2.3 to 11.9 m/s: thermal resistance 0.92 to 1.20x, **pressure drop 1.7 to 4.1x too high**, worse with speed. Two causes. The lattice solver's turbulence model adds viscosity at the walls that laminar air does not have (a plain laminar passage at Re about 2,000 reads 2.9x too high on 10 cells across and 1.7x on 20), so `duct_flow` now takes a laminar solver under Reynolds 2,300 and `settled_duct_flow` halves the cell until the drop settles: 8.6 and 8.3 Pa on two grids at 2.3 m/s, against 7.7 by the textbook formula. The 4.8 Pa measured fits the textbook only if the plotted speed is that between the fins (5.1, and loadpath 5.5); the original paper could not be opened to tell. The two faster points are past Reynolds 2,300 and **have not settled**, which the report says. Do not size a fan on those. |
| Still-air heat sinks (`"convection": "natural"`) | Matched published experiments | Polished aluminium sink, heat measured by calorimetry (Kirinčić et al. 2025, 5.7 to 14.5 W, not used to set anything): base temperature rise 0.97 to 1.04x. 24 tests of five machined aluminium sinks (Mostafavi 2012, 9 to 51 W): 0.96 to 1.88x, median 1.18x, too hot except at 6 mm fin gaps (0.96 to 0.99x). **That depends on the emissivity.** The thesis states 0.8, which gives 0.72 to 1.34x, too cool in 21 of 24; its photographs show bare metal and the same laboratory later measured 0.09, used here. Bare metal is 0.09 by default and the report warns when a study gives no emissivity. |
| Still-air vertical plate | Measured data (fitted) | loadpath uses Churchill and Chu's correlation, which was drawn through these 19 points: 0.82 to 1.28x. This is the scatter it carries, not a blind check. |
| Temperature history of a printed wall (ABS) | Matched published experiment | NIST infrared films (Seppala and Migler 2016), the new road and the two under it: within 11 °C at 0.1 s and 5 °C from 0.3 to 1.5 s; 12 to 14 °C too cool at 4 s, probably because the air over the heated plate is warmer than the 35 °C assumed. |
| Laser melt pool size and cooling rate | Not modelled | The NIST AM-Bench 2018 tracks are recorded as a dataset with no model to run. |
| Gyroid cell friction and heat transfer | Cross-checked | Water-side Nusselt within 1-2% of an independent LBM code's results on the same cells; friction about 10% lower. That code is also a simulation. |
| Turbulent flow (Re above about 2000) | Not supported | The heat solve is unstable or model-dominated there. |
| Heat sink and cold plate ratings | Simulation only, grid-checked | Conjugate LBM flow plus finite-volume heat, energy balance closed to 1e-6. Results still move about 8% per grid refinement; differences smaller than that are ties ([cold plate case study](case-studies/cold-plate.md)). |
| Two-fluid heat exchanger effectiveness and pressure drop | Simulation only | Effectiveness-NTU rating from cell correlations; whole-exchanger porous and LBM runs disagree with the rating by up to 2x on header losses. |

The matched rows are datasets in `loadpath/evals/published/flow` and `heat`, each naming its source, what had to be
assumed and what was left out; the readings are in `loadpath/evals/published/results`. Rerun them with
`python -m loadpath.evals.published.run flow heat` (about two hours on four cores; `--only plate` or `--only road` take seconds).
Several measurements were read from a later paper that quotes or plots them; those datasets say so.

## Propellers and rotors

| Claim | Label | Evidence |
| --- | --- | --- |
| Static thrust and power of printed propellers | Published tests | Against the UIUC database's static tests of the 3D-printed NR640 (Clark Y sections; 5 and 9 in; 2, 3 and 4 blades; two pitches), three speeds each: CT +8% mean, 14% RMS; CP -4% mean, 14% RMS. The 2-blade 9 in props are within about 10%; 3 and 4 blades read 15-25% high on thrust, and the 20 deg pitch reads about 20% low on power (`tests/test_propeller.py`, [PROPELLERS.md](PROPELLERS.md)). |
| Rotating blade bending and frequencies | Analytic | Cantilever tip deflection within 2%; first rotating flap frequency within 3% of Southwell's w0^2 + 1.193 Omega^2; torsion against its closed form within 2%. |
| Elastic twist of a spinning printed blade, motor and pack model | Simulation only | Centrifugal twisting moment, pitching moment and lift offset on a strip beam; three-constant motor behind the ESC's and pack's resistance. No thrust-stand check yet. |

## Build simulation (warp and residual stress)

| Claim | Label | Evidence |
| --- | --- | --- |
| LPBF distortion, IN625 | Measured data (fitted) | One inherent-strain factor fitted to the NIST AM-Bench 2018 bridge; then all 11 measured ridges within 7 µm rms. Because the factor was fitted to this data, this shows the model can describe it, not that it predicts blind. |
| LPBF distortion, IN718 | Matched published experiment (blind) | NIST AM-Bench 2022, same bridge: the free end rises 1.41 mm against 1.81 measured (-22%), with the IN625 factor and the modulus basis it was fitted on (200 GPa). The as-built datasheet modulus (160 GPa) gives 1.76 mm. |
| LPBF distortion, 15-5 PH | Measured data (blind miss) | The IN625 factor reads 61% high on the same bridge in 15-5 PH; 15-5 PH has its own fitted factor. Ti-6Al-4V, 316L and AlSi10Mg use the IN625 factor and may be off by 2x. |
| FDM warp, ABS | Measured data (fitted) | Fitted to Armillotta et al. 2018 bars: 0.16 mm rms (24%), and misses their warp peak at 2-4 mm thickness. |
| FDM warp, PP | Measured data (blind) | Samy et al. 2022 plate: 0.53 mm predicted against 0.80-1.25 mm measured. A check of magnitude only. |
| FDM warp, ABS blocks | Matched published experiment (blind) | Nine block sizes on an open printer (30-120 mm long): predicted over measured corner lift 0.97-1.71, median 1.45, and 3.0 on the 90 x 90 mm base. Solid model, 20% infill prints; the short block is not grid-converged. |
| FDM warp, thin PLA | Matched published experiment: **miss** | A 0.4 mm strip 178 mm long lifts 4.2 and 6.8 mm at its ends; loadpath says 0.00. |
| FDM warp, PETG, ASA, nylon | Simulation only | No measured case found. The PETG warp bars in the calibration kit are the planned check. |
| SLS warp | Matched published experiment: **miss** | A 50 x 10 x 1 mm PA12 bar curls 0.17-0.51 mm over sixteen machine settings; loadpath says 0. The model bends a part only where thick and thin sections meet. |

## Fatigue, creep and warp against published tests

`python -m loadpath.evals.published.run fatigue creep warp` predicts sixteen published datasets (a seventeenth is
recorded as unmatched), each quoted with its source, licence and what had to be assumed in
`loadpath/evals/published/{fatigue,creep,warp}/`; the readings are in `loadpath/evals/published/results/`, and
`tests/test_published_fatigue.py` pins them. Rows a constant was fitted to are marked `calibration` and left out of the
numbers here (`bench/fatigue_fit.py` fits them).

- **Fatigue.** The PLA design curve scaled by strength is a safe line for PLA, ABS, ASA and PC-ABS, by 1.4 to 5 times
  in stress. PC and PA12 broke below what loadpath allowed (PC by up to 1.8x, printed nylon 12 1.4x, sintered PA12
  1.9x), so since 2026-12-31 they have curves of their own, and a report that uses one says so. PA12's is fitted to one
  paper's bars at 168 C build temperature under fully reversed load at 5 Hz; it is a safe line for that paper's best
  setting, two other papers and printed nylon 12, but still up to 1.12x high at 40 C. It is very cautious for slow
  one-way loads: 40 MPa held for 38000 cycles where it allows 14. PC's is one paper, ten bars.
- **Creep.** PA12's creep now rises with stress, as the tests do, instead of a flat 0.8 of the elastic strain at 1000 h
  (the bars: 1.2 to 2.2). In the first hours creep grows as about t^0.5 in ABS and PLA, not t^0.2, so short holds
  there read low by up to five times.
- **Warp.** The IN718 bridge bends to the right shape at 0.78-0.93 of its measured rise. ABS blocks on an open printer
  read high (median 1.45), most on wide bases. Two thin parts that curled in the tests stay flat in the model: a 0.4 mm
  PLA strip and a 1 mm sintered PA12 bar. Do not read a zero there as "will not warp".
- **Still unmatched.** Fatigue across the layers (the one open source with upright bars never states its stress), creep
  rupture, clamp-load relaxation, fatigue of PETG and TPU, creep past 1000 h.

## What is not modelled

- Contact between parts, friction, bolt preload beyond a simple preload case.
- Print defects: voids, under-extrusion, seams, moisture in nylon.
- Plasticity in the structural check (it is linear elastic up to the
  strength; the safety factor is strength over peak von Mises).
- Turbulent heat transfer.
- Frequency effects in fatigue (self-heating), variable-amplitude loading
  beyond Miner's rule.

If you need any of these for a decision, test the printed part.
