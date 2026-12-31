# What to work on next

The one place to look before picking work. It points at the documents that hold the evidence and does not copy
them. Last reviewed: 2026-12-31. Update it in the same commit that closes or opens an item (see "Keeping it
current").

Rules for choosing (from AGENTS.md): physics decides, not a heuristic; favour what most users hit; speed and accuracy
move together; never tune on `loadpath/evals/heldout`; a fix that helps one part is judged on the whole eval table.

## Focus areas for an ideal design and engineering suite

Question (2026-12-31): which areas, worked in what order, move loadpath toward a suite an agent can use for any
manufactured part, not only printed ones? This ranks the lists below by what stands between a user and a part they
can trust. Measured facts are marked; the ranking is judgement.

Each item has an id, a measure, where to start, a check and an eval. Claim and landing rules: [SWARM.md](SWARM.md).
Eval ids are those of `python -m loadpath.evals.truth.run --list`; coverage by industry and process is the table in
[BENCHMARK-MODELS.md](BENCHMARK-MODELS.md). Where an item says "none yet", writing that eval is its first piece.

**F1. Proof against broken parts.** Nothing predicted has met a measurement: the structural checks (calibration
coupons not yet printed), the antenna solver (no network-analyser trace yet, [ANTENNA.md](ANTENNA.md)), the flow
solver (Reynolds number capped, reference unresolved) and the thermal model. Every other claim rests on this one.
- Measure: rows of predicted against measured, by physics.
- Start: [CALIBRATION.md](CALIBRATION.md) (print and break the coupons), [VALIDATION.md](VALIDATION.md), `loadpath/calibration.py`.
- Check: the kit writes `predictions.json`; each broken coupon is a row against it (CALIBRATION.md).
- Eval: none yet (needs measured data; published experiments are in `tests/test_published_experiments.py`).

**F2. Speed and memory on whole jobs.** Measured, on a first change benchmark of 3 real parts: loadpath met 6 of 9
requirement changes and plain CAD code 5 of 10; loadpath's parts were lighter where both passed, but runs took
10 to 85 minutes against 0 to 20 and ran out of memory 5 times (benchmark thread; the harness is not in the repo
yet, so re-run before quoting). A suite that loses on time loses the user even when it wins on mass.
- Measure: wall seconds and peak memory per case, same pass rate and masses inside noise.
- Start: the Speed list below, [SPEED-LOG.md](development-notes/SPEED-LOG.md); memory kills are named in GENERAL-DESIGN gap 12k.
- Check: `python -m loadpath.evals.run <case>` before and after, on a stated box.
- Eval: the slowest fast-tier truth cases (`--list`), and the enclosure cases named in Speed item 3.

**F3. Changing a design, not regenerating it.** The benchmark above is the test: move a hole, change a load or a
material and get a small, explained diff.
- Measure: share of changes that pass, and minutes per change.
- Start: [REBUILD.md](REBUILD.md), `loadpath/studydiff.py`, `loadpath/warmmap.py`; Performance item 9 below.
- Check: `tests/test_rebuild.py`, `tests/test_survive_changes.py`; `loadpath/evals/survive` holds change cases.
- Eval: `loadpath/evals/survive` (not part of the truth list).

**F4. A shop can build from it.** Drawings, GD&T, tolerance stack-up (gap 14a) and the DFM rules of milling,
moulding and sheet work (gap 14c) are not built; the library says how to print a part and not when to make it
another way.
- Measure: one truth-suite part dimensioned and toleranced to a shop's checklist; DFM checks per process, each with a
  source for its limit.
- Start: `loadpath/fits.py`, `loadpath/dfm_reference.py`, GENERAL-DESIGN.md gaps 14a and 14c.
- Check: new tests beside each rule; a machined and a moulded part from the shared set run through it.
- Eval: none yet (needs a machined and a moulded case in the coverage table).

**F5. Crisp real inputs and Class-A surfaces.** Rounded corners, creased shells and highlight ripple (kernel items
1 to 3 below). They decide whether a designer's exterior survives a trip through the suite.
- Measure: distance to the answer-key STEP (mm) and the Class-A extrema count, per case, in the truth baseline.
- Start: [TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md), [CLASS-A.md](CLASS-A.md), `loadpath/primitiveread.py`, `loadpath/creasedread.py`.
- Check: `python -m loadpath.evals.truth.run <case> --gate regressions`.
- Eval: the surfacing cases in `--list` (SO-ARM101 links, the mouse shells).

**F6. Breadth of function parts.** Snap fits by strain, ducts from ports, gears, springs, welds and shafts, linkages,
and a material chosen by performance index (gaps 12, 14b, 14d, 14e). Each is a common request with no route.
- Measure: a part of that kind designed from a sentence and passing its own check; first-try pass rate on the
  held-out set does not fall.
- Start: GENERAL-DESIGN.md gaps 12 and 14b to 14e; `loadpath/hardware.py`, `loadpath/handcalc.py`.
- Check: a test beside the new rule, then the whole eval table.
- Eval: none yet for most (add a real part per kind to the coverage table first).

Leave out for now: more optimizer iteration speed (measured 1.4x at most, above), editor and viewer polish
(the suite is a library for agents), further parity rows against other tools (all rows covered; depth is the
gap), and any new representation or language until it beats today's loadpath on changes it was not built around.

Two checks to keep honest: quote a speed ratio only with both times and the box; and run the held-out set
untouched by tuning.

## Target: 100x, on two tracks

Each track has its own measure. A change that moves one must not cost the other (same pass/fail, safety factors,
masses inside noise).

### Speed (run time, end to end)

Measure: wall seconds of a whole case on a stated box, before and after, with the design identical
(`python -m loadpath.evals.run`, log in [SPEED-LOG.md](development-notes/SPEED-LOG.md)).

Measured so far, and only this: the arm-link-driven case on a Mac 3179 s to 523 s (6x), of which the confirming
check went 2710 s to 40 s (68x); enclosure-smart-button 2520 s to 469 s (5.4x); a 4K lit render from 4.4-6.5 s to
1.6-3.0 s. The arm-link case on the cloud box is 372 s, with the baseline run at 421 s, so there it is about 1.1x.
**No whole case is near 100x.** Earlier chat figures of "20x" are not backed by a before/after pair in the log;
do not quote them. Quote a ratio only with both times, the box and the design check.

Open, in order of weight (the budget is in SPEED-LOG.md, "A budget for 100x"):

1. **Find stalls on more parts.** The large factors so far (68x confirm, 26x Mac solver, 5x SDF sign) were stalls,
   not general speed. Sweep the shared benchmark set with solver timing events and fix any solve over 100 s or
   300 CG iterations. The 24-case sweep (suite-79774ad on the iMac branch) found one more (wrist-link-mjf, fixed).
2. **Candidate screen** (coarse bisection for the volume fraction, fine outcomes calibrated by the fine/coarse
   margin ratio): about 1.5-2x on the arm link. Parallel outcomes on idle cores: 1.3-1.8x.
3. **Enclosure cases** are most of the sweep's hours (desk-hub 2 h 9 min, tool-grip 14 h, speaker 2 h 20 min,
   remote killed after 2 h 46 min by memory). Mesh distance queries and the cover's constrained rounds (stop rule
   in main, b64ea63) are the two causes found.
4. **Flat shares** (each 3-6% of the arm link): reconstruct's member-hold distance and axial-smooth eigh, the
   optimizer's per-iteration assembly and sparse add/slicing, cut-cell grid build, thin-member submodels.
   Together about 1.2x.
5. A seated tet check still takes 27 min on the worst held-out case (GENERAL-DESIGN.md gap 12k).
6. Small parts that pass take 16 to 50 minutes (gap 8).

Dropped: "optimizer iteration cost is the 100x lever". Measured on 2026-12-22: the optimizer's solves are 27% of the
search thread's wall time (the 43% was a share of CPU samples over all threads), so making them free is 1.4x.
**On the arm link, no stacking of the safe items reaches 100x** (about 3-5x on the cloud box; one full-resolution
outcome plus the confirm is ~80 s).

### Performance (what comes out)

Measures: mass at the goal safety factor; first-try pass rate on the held-out set (rules in its README); truth-eval
error against real designer CAD (`python -m loadpath.evals.truth.run`, [TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md)); Class-A
extrema counts (`loadpath resurface` check).

Open, in order of weight:

1. **Physical proof.** Nothing is validated against a broken part. Calibration coupons exist
   ([CALIBRATION.md](CALIBRATION.md)); they need printing and breaking. (gap 13)
2. **One suite, run on every commit.** Real designer parts with answer keys across surfacing, strength, fit and
   printability. The truth suite is the base; extend it, do not start another. ([TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md),
   [VISION.md](VISION.md))
3. **Class-A highlight ripple.** Every car face and most bench faces still fail the extrema count; the fair-ribbon
   and fitting work reduces it but does not remove it. ([VISION.md](VISION.md), [CLASS-A.md](CLASS-A.md))
4. **Enclosure from a sentence.** Placement fails with an error naming the wrong component, and is slow. (gap 11)
5. **Function parts with no route:** a prescribed deflection as a load (the snap itself), a duct designed from its
   ports and flow. (gap 12)
6. **Strength set by something the study drew:** how much radius a notch needs; a bore held rigidly all round
   ([PHYSICS.md](PHYSICS.md) open item 1); the PETG/PLA reading length is assumed. (gap 7)
7. **Joint capacity:** an insert's or wood's own rating; clamp force on a tube. (gap 9)
8. **Governing limit named in `check`** before a run, not after two failed tries. (gap 10)
9. **Editability:** warm start for moved features, local surface refit, stable IDs beyond named faces
   ([REBUILD.md](REBUILD.md)).
10. **Drawings and tolerances:** fits, GD&T, dimensions a shop can build from. Not built.
11. **Bending near loads and supports in the other checks.** The main check reads it since 2026-12-26
    (`sectionread.py`); the lattice checks (`homogenized.py`, `resolved.py`) and `multimat.py` do not, and say so
    when more stress sits there than they count. A lattice needs the section taken over whole cells, a two-material part
    over each material's own thickness. The switch optimizer's stress limit (`stresslimit.py`) does not read it
    either; its delivered part goes through the main check.
    The stress-limited optimizer (`constrained.py`) reads both since 2026-12-26. On the MBB beam (three grids, 1 mm tets)
    the stress beside a support came out a median 1.32 of the limit it held, most 1.50; before, 1.60 and 1.81. What is
    left is the change from the design grid to the meshed part. ([PHYSICS.md](PHYSICS.md) section 2)
    The tet check reads a part within 1.4 times its goal again on finer elements until the safety factor settles to 5%
    (`crosscheck.settle`, 2026-12-27), and counts one that does not lower. The voxel checks have no such rule.
    A search can also pick on voxels what its tet confirm must refuse: the robot turret's base screws carry
    1010 N each (moments about the screws) through the plate under the heads, 18 MPa of shear on a 6 mm head's rim
    at 3 mm. Tets at 1.5 mm read 1.41 on the part as delivered (3.5 mm under the heads) where voxels, as thick as the
    plate, read 1.91. The study now puts the hub on the flange (z = 120) with 7.5 mm under the heads and a J1
    acceleration case (13 N.m rated, arm stretched: 32.5 N sideways plus the torque) in place of the 20 N lateral
    one: 185.9 g, voxel 2.13, and tets 2.66 with the screw bores held rigidly; drawn as they work (bores held
    radially, head seats pushing the plate toward the flange, the flange face pushing back) that part read 1.34.
    Four steel dowels now carry the torque and a 2 mm chamfer at each screw bore's flange end takes the peak off
    the bore's edge: 185.75 g, tets 2.38 at 1.6 mm (reach 3.06, J1 2.49 and 2.38), 2.02 by the settle rule, which
    could not read finer for memory. On paper only, not tested; the worst screw pulls about 480 N, so a 1,258 N
    insert datum (MJF PA12, not our glass-filled SLS, unconfirmed) is 2.6 and the short-insert 813 N is 1.7.
    A 6.0 mm plate read 2.16 on the reach case and 1.69 with
    the J1 case. A tet read must hold its contact band fixed when the element size changes: the default band is
    twice the element size, so refining to 1.2 mm moved the read onto the rigid screw support's edge and dropped
    2.66 to 2.18; with the band held at 3 mm, 1.5 mm and 1.2 mm read 2.66 and 2.65. The screw's force over its
    head's rim is known from the reactions: check that by
    hand formula before the search, and say so. Open: an insert's own pull-out at about 1 kN is not checked.
    **Candidate: a local cut-out model.** Cut the region round one bore, drive its cut faces with the displacements
    of the full solve, refine only there, and read stress at the material's averaging distance (scripts were
    scratch, not in the library). On the turret it showed that the point peak at the bore edge never settles
    (27, 31, 37, 92 MPa from 1.6 to 0.2 mm) while the averaged read does (21.4 to 20.4 MPa), and that a 2 mm
    chamfer is the lever (16.5 to 18.1 MPa; 1.5 and 2.5 mm read 19). Limits: the cut faces take displacements from
    a full solve with a rigid flange seat; two of five cut radii (10 and 11 mm) put a spurious maximum 3.8 mm from
    the bore, where the full solve reads 12 MPa (cause not found), and a 6 mm cut sits too close to the peak;
    a real PA12-GF flange body (contact, frictionless or bonded) read the same as the rigid seat on the bore, but
    its effect on the screw loads was bounded only by a hub model that over-read them 2.5 times (ratio 0.95).

Gap numbers refer to the table in [GENERAL-DESIGN.md](GENERAL-DESIGN.md), which holds the evidence and the history.
Items marked Fixed there are not repeated here.

## Toward a general kernel

Question: what stands between loadpath and a geometry-and-engineering kernel that agents and other tools can build
ordinary parts on, not only optimized ones? Checked against the repo on 2026-12-22. Built: exact booleans
(`loadpath/booleans.py`), blends (`primitiveblend.py`, `snapblend.py`), section building (`sections.py`), SubD to
STEP (`subd.py` and its layout, crease and G2 modules), fits (`fits.py`), checks on every build. In order of weight:

1. **Rounded corners and very lumpy parts.** Parts of flats and cylinders keep their edges since 2026-12-22
   (`primitiveread.py`, `primitivesolid.py`; [TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md)): at the lumps read off a real generated mesh the
   SO-ARM101 arms land 0.037-0.040 and 0.044 mm from the STEP (input 0.042, 0.047; the cage 0.092, 0.106) in 80-140 s, on every
   jittered copy tried. Left, in order: (a) the blend faces ripple where a round turns a corner. These are
   tori, 5% of the arms' area: read them as a third kind of surface (cutting roundings out as strips, as item 2 does, needs a
   clean mesh); (b) at "typical" lumps, nine times larger, the arms are
   declined and still go through the cage (0.413 and 0.434 mm for 0.423 and 0.469), because their small faces hold too few
   lumps to be told apart; (c) time: 60 s was the target, and reading and repair rounds take most of it. Flipper One still
   fails; base, wrist and rotation are ungraded.
2. **Creased organic shells, what is left.** Clean ones export as a valid STEP since 2026-12-23 (`creasedread.py`; numbers in
   [TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md)): all three Ploopy mouse shells are cut along their own sharp lines and along the edges of
   their roundings, a trimmed face a region, no cage. Long roundings went into ordinary spline faces once cut out as strips; no
   rolling-ball surface was needed. Their waves, seen only in zebra stripes, are mostly gone (causes in
   TRUTH-EVALS). Open, in order: (a) time, 210-750 s on 4 shared cores, most of it fitting and repair rounds; (b) skins
   are fitted past the ragged cuts since 2026-12-25 (`_eased`), which cleared the button cover's slots, tips too, and the top shell's
   flank; what is left is roughness in the tight roundings and a small patch at the top shell's hinge; (c) repairs still split faces that a designer would draw as one, and which ones depends on the meshing; (d) joins
   that should be smooth meet within 0.5 degrees over most of their length, not all, and the thinnest faces cannot be graded, so
   there is no Class-A grade; (e) a creased shell with lumps (a generated mesh) has no whole sharp lines to cut along and still
   goes through the cage, whose creases stop in the middle of a surface.
3. **Class-A is not reached** on cars or most bench faces (ripple, above). Plain smooth parts pass.
4. **No physical validation.** Predicted against broken is zero rows so far.
5. **No drawings or tolerances.** Fits exist; GD&T and dimensioned drawings do not. A shop cannot build from the
   output alone.
6. **Editability is partial.** Named faces survive an edit; stable IDs for assemblies do not exist. Region edits on
   STEP are low priority on the bake-off list.
7. **Speed.** An agent iterates in seconds; whole cases take minutes to an hour (Speed, above).
8. **Open bake-off item:** a tube-tip star render (needs Connor's render).

Short answer: the pieces for ordinary parts exist; what separates a kernel from a toolbox is that real inputs (crisp
edges, creases, lugs) are still rounded, nothing is checked against a broken part, and there are no drawings. Close
1 and 2 first; they are measurable on the truth suite.

## What was checked, and what is carried over

Checked on 2026-12-22 against current files: the speed ratios and the arm-link time shares (SPEED-LOG.md); the
`so101-under-arm` numbers (`loadpath/evals/truth/baseline.json`); that the gap numbers cited exist in the
GENERAL-DESIGN.md table (the freshness test); that the booleans, blends, sections, SubD and fits modules exist.
Carried over from logs, not re-run: the mouse-shell crease and memory findings (bake-off thread, 2026-12-19), the
27 min seated tet check and the 16 to 50 minute small-part times (GENERAL-DESIGN.md), the enclosure-case slowness
(SPEED-LOG.md baseline, an early number), and every Class-A claim (VISION.md, 2026-12-14). Re-run before acting on
them.

## Strength-first search: what the 2026-12 test left open

Evidence and runs: `loadpath/evals/strengthfirst/README.md`. The default stays search first. Two things there are worth a
lever of their own: the constrained loop delivers the lightest passing trial of only 2 to 6, so the delivered safety
factor lands up to 1.7x over target (bracket, 9 runs), because mass against the stress limit is not smooth and the tet
reading sits 5 to 19% above the voxel reading it steers on (one trial read 30% below); and the optimizer's own buckling
limit (sf x kb / t) falls to 0.35 of the goal in some runs, which is its internal scaling, not the part (the delivered
parts read 6.1 and 9.3 against 2.5), so it is not a fault but it hides what the optimizer is holding.

## Volume-fraction floor for parts with little drawn material (2026-12-30, option)

The search stops at a fixed `_VF_MIN` of 2% of the design space and says so (`governedBy: volumeFraction floor`). On the shelf milled-6061 study that floor equals the drawn material (preserved cells about 54 g, delivered 51 g), so nothing lighter exists. A limit set by the preserved volume would matter only for parts whose drawn material is under 2% of the space; it changes every run, so test it on the eval table first (no case newly failing or heavier, report run time).

## Keeping it current

- Close an item by deleting it here and recording the result in the document that holds its evidence (the gap
  table, SPEED-LOG.md, VISION.md). Do not leave history in this file.
- Open an item by adding one line with a measure and a pointer, in weight order.
- Re-check "Measured so far" against SPEED-LOG.md whenever a speed commit lands; `tests/test_doc_claims.py` fails
  if this file is more than 60 days old or points at a gap number that is missing from GENERAL-DESIGN.md.
- Reviews (research passes, issue scans, eval runs) that find a gap add it here rather than in a new document.
