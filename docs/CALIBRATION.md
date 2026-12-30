# Calibrating against real prints

Every number loadpath reports rests on a material card (Young's modulus,
strength, density) and the process's across-layer factors. Those come from
datasheets. A given printer, filament and slicer profile move all of them,
and nothing in the evals is a physical measurement (finding #4 in
[assumption-audit.md](development-notes/assumption-audit.md)). `loadpath/calibration.py`
closes that loop with coupons you can test at home and a fit that writes a
calibrated card.

You need a kitchen scale, a few weights you can hang (water bottles weighed
on the scale are fine), a ruler, a luggage scale with a max-hold for the
break tests, and a 5 mm drill bit for the hole-fit coupons. Calipers help
but are optional: without them the fit uses the coupons' designed sizes.

## 1. Print the kit

```bash
python -m loadpath calibrate kit --material petg --out calibration/
```

| Coupon | Printed | Test | Gives |
| --- | --- | --- | --- |
| F-XY | flat | cantilever, hang 0.2 / 0.5 / 1 kg, read the drop | E along the layers |
| F-Z | standing | the same | E across the layers (`stiffnessAcrossLayers`) |
| T-XY | flat, two copies | pull to break with a luggage scale | tensile strength |
| T-Z | standing, two copies | the same | strength across layers (`interlayer`) |
| L-GY | flat | cantilever with a gyroid core | how a printed lattice compares with `lattice.SHEETS` |
| H-XY | flat | push a 5 mm drill bit's shank through 12 numbered holes, write go / no-go | hole bias along the build (`holeBias`) |
| H-Z | on its long edge | the same | hole bias across the layers (`holeBiasAcross`) |
| H-PEG | standing | the smallest H-XY hole each peg goes into | the drawn clearance a printed pin needs in a printed hole |
| S-XY + S-KEEP | flat | push 6 or 7 snap plugs, each bent harder, through the keeper; note which mark | the strain a snap may take along the layers, once and over ten closings, and the push |
| S-Z | standing | the same | the same across the layers |
| X-.. (with `--crush`) | either | crush under growing weight | the lattice crush plateau for impact.py (see below) |
| K-25 (with `--crush`, TPU only) | upright | a dead weight for a week, read the height | TPU creep rate for viscoelastic.py (see below) |

Every coupon's mass gives the as-printed density. The STLs sit on the bed in
their print orientation and fit a 180 mm bed. Print them at 100% infill with
the walls, layer height and temperatures you use for real parts; the
cantilevers are 12 x 5 mm, so the walls fill most of them anyway.

The kit also writes `predictions.json` (what the starting card predicts for
each coupon) and `measurements.json` (the form to fill in).

## 2. Test and write it down

Masses in grams, lengths in mm, loads in kg. A cantilever's `points` are
`[kg hung, mm the hole dropped]`; with three or more the fit takes a slope
with an offset, so a slightly wrong zero or a settling clamp does not bias
the modulus. Measure each beam's width and thickness with calipers: the
modulus goes as 1/thickness³, so 0.1 mm on a 5 mm beam is 6%. A break that
starts at a hole or a taper instead of the gauge is flagged (it reads low).

### Hole fits (go / no-go, no calipers)

A printed hole is not the hole that was drawn (fits.py: FDM holes come out a
few tenths small, more across the layers; powder sinters onto SLS walls).
The H coupons measure your printer's error with a drill bit, whose shank is
ground to a few hundredths of a millimetre. H-XY's holes are drawn 0.05 mm
apart round the bit's size (the starting guess puts the change near hole
6); push the smooth shank into each hole by hand from the numbered face and
write `true` (it passes all the way through with finger pressure) or
`false` (it stops, or needs forcing; never force it) in `go`, hole 1 first.
`smallestGo` (the first hole that passed) is enough on its own. The bias is
the bit's diameter minus the drawn size at which holes start to pass it,
good to +-0.025 mm; print two copies and give a list per copy to see the
scatter (holes out of order are counted and noted). With a different bit or
pin, set `gaugeDiameter`, or make the kit round it with
`calibrate kit --hole-gauge 4.76` (a 3/16" bit) so the change stays inside
the row. For TPU count a hole as go only if the shank slides through
without stretching it.

H-PEG's pegs are drawn at H-XY's first four sizes. For each, write the
number of the smallest H-XY hole it slides into (`entersHole`): that gives
`holes.printedSlipClearance`, the drawn hole-minus-peg clearance a printed
pin needs to slide in a printed hole (hinges, print-in-place), and with
H-XY the pegs' own bias.

### Snap fits (a ladder, no measuring)

`loadpath split` sizes every snap so its beam stays under an allowance
(shells.snap_allowable), and that allowance is a house rule taken from
the card's elongation: 60% of the strain at yield, 30% of the strain at
break, capped at 5%. The S coupons measure it instead. Each S-XY plug is
a handle with two fingers whose barbs stand 1.1 mm proud; pushed through
an S-KEEP hole with 0.1 mm clearance a side, every finger bends 1.0 mm.
The fingers get shorter from plug 1 to the last, so the strain at their
roots climbs, 1.5 t y / L^2, from well under the house rule to about three
times it (PETG along the layers: 1.8, 2.5, 3.1, 4.0, 5.2, 6.7 and 8.9%,
against a house rule of 3.1%).

Set the keeper on a kitchen scale over a gap and push each plug in, plug
1 first, until it clicks. For each, write `closes` (it clicked in),
`marked` (a white haze at the finger roots, a crack, or a finger that
stays bent once the plug is out) and `pushKg` (the peak on the scale;
leave it null past the scale's range). Then close it nine more times and
write `held10` (it still clicks in and holds). Stop at the first plug that
breaks. The fit takes the last plug that closed clean, with every plug
below it clean too, as `snaps.strain`, and the last that survived ten
closings as `snaps.strainRepeated`; S-Z does the same across the layers.
A ladder whose every plug closed clean says the allowance is at least its
top step, and says so. `snaps.pushFactor` is the measured push over the
beam formula's (cut cells read about half: the formula loads the beam at
its free length and the barb sits further out). A card with these numbers
replaces the house rule in every `loadpath split` on that card's process,
and scales the reported push.

The ladder steps 1.3x apart, wider than the print's own error: a hole
that prints 0.1 mm small bends the fingers 1.05 mm instead of 1.0, 5% more
strain.

## 3. Fit

```bash
python -m loadpath calibrate fit calibration/measurements.json \
    --predictions calibration/predictions.json --name petg-a1mini --save
```

The fit uses closed-form beam theory, not the voxel model, so the card is
measured independently of the solver it feeds. It writes a card with:

- `material`: E, strength, density, pasteable into any study as a custom material;
- `process`: `interlayer` and `stiffnessAcrossLayers` for that printer, and `holeBias` / `holeBiasAcross` from the hole coupons (every fitted hole in a study on this card is then drawn for them, fits.py);
- `holes`: the hole-fit evidence, `printedSlipClearance` and `pegBias`;
- `snaps`: the snap allowance along and across the layers, once and over ten closings, and the push factor (used by `loadpath split`);
- `lattice.stiffnessFactor`: printed gyroid stiffness over the homogenized model, at the density that actually printed (wall-width error taken out);
- `parts` and `modelFactor.stiffness`: for each part test, measured stiffness over verify's prediction at the calibrated modulus: what the voxel model, bonded joints and slicer fill still miss;
- `kept`: what had no measurement and stayed at the starting card.

With `--save` the card goes to `loadpath/calibrations/<name>.json`, and a
study can then say `"material": "petg-a1mini"`. Its `process` factors apply
to a study whose process is the same type, unless the study sets its own.

## Crush coupons (impact and bumpers)

`impact.py` predicts how hard a lattice core pushes back while it crushes:
the plateau. That number decides whether a bumper meets its force limit, and
it comes from a perfect-cell model, good to about ±25%. Two gyroid crush
blocks pin it down for your material and printer:

```bash
python -m loadpath calibrate kit --material pa12 --process sls --crush --out calibration/pa12/
python -m loadpath calibrate kit --material tpu --process fdm --crush --out calibration/tpu/
```

Each block is a gyroid core between two solid plates. There are two
densities, so the fit gets both the level and how fast it rises with
density. The cell is sized so the thinner block's walls are the process
minimum.

| Coupon | Size | Predicted plateau | Load to start it |
| --- | --- | --- | --- |
| PA12 X-20 (SLS) | 24 mm cube, 12 mm cells | 2.6 kN | 17.8 kg in the bucket at 15:1 |
| PA12 X-30 (SLS) | the same | 4.2 kN | 28.8 kg at 15:1 |
| TPU X-25 (FDM) | 19 mm block, 9.6 mm cells | 30 N | 3.1 kg on top |
| TPU X-40 (FDM) | the same | 77 N | 7.8 kg on top |

Weigh each block first: its mass gives the density that actually printed,
and the fit compares the model at that density.

**TPU: weights on a plate.** Stand the block on a table and lay a small
board or a hardcover book on it. Add weights one at a time (water bottles
weighed on a kitchen scale; count the board). After each one, write down the
total kg and how far the top has come down (calipers, or a ruler against
the board). It holds, then squashes in one go at the plateau and stops when
the walls touch. Add one or two more after that. TPU springs back; note how
far, for interest.

**PA12: a 15:1 lever and a bucket.** PA12 needs kilonewtons. A stiff board
about 1 m long (a 2x4) gives that from a bucket of water:

1. Hold one end of the board down under something that cannot lift: a
   strap round a heavy bench leg, or the underside of a bolted shelf.
2. Stand the block on the floor under the board, 1/15 of the way from that
   end to the bucket's hook (6.7 cm on a 1 m lever).
3. Hang a bucket at the far end and pour water in a litre at a time.
4. After each litre, write down the bucket's total kg and how far the
   board's end has dropped from where it started (a ruler against a pencil
   mark on the wall).
5. Weigh the board once; the fit counts half of it at the bucket.

Wear safety glasses and keep feet clear: the board drops several
centimetres when the block gives way. A makerspace or university press also
works. Then set leverRatio to 1 and write each reading as
[force in N / 9.81, crosshead travel in mm].

In `measurements.json` each X- coupon has `points` as
`[kg, mm the load point dropped]`, plus `leverRatio` (1 for weights on top)
and `boardKg`. The same `calibrate fit` command adds a `crush` block to the
card:

- `factor`: measured plateau over impact.py's, at the printed density (geometric mean of the two blocks);
- `p` and `D`: the measured density exponent and coefficient;
- `densificationAlpha`: from how far each block ran (eps_D = 1 - alpha rho);
- per block: the load bracket it gave way in, the strain it ran to, the density it printed at.

Save the card (`--save`) and use its name as a field graph's `material`.
The `impact` block then scales its plateau by `factor`, so a bumper graded
from that card is sized for your printer.

### TPU creep block (K-25)

TPU feet and pads are viscoelastic: they sag further over months under a
steady load, and are stiffer than the card's E in a vibration or a knock.
`viscoelastic.py` models both with one number, the creep rate m (deflection
grows by m per e-fold of time: 1 + m ln(t / 10 s)). The default, 0.045,
comes from a published 100-minute creep test on printed TPU; your
filament, print settings and room may differ by a factor of two.

K-25 is the low-density TPU crush block made 3 cells tall. The test needs
calipers, a kitchen scale and a week:

1. Measure the coupon's height unloaded (`heightUnloaded`).
2. Stand it on a table, lay a small flat board on it, and load it to the
   `loadKg` in `predictions.json` in all (about 1.5 kg, half the load that
   buckles it), board included. Do it gently and in one go, and start a
   timer.
3. Read the height at two opposite corners of the board and average them,
   at roughly 1, 10 and 60 minutes, 10 hours, 1 day, 3 days and a week.
   Write each as `[minutes since loading, height mm]`. The predicted sag is
   about 0.55 mm at 1 minute growing to 0.75 mm at a week, so read to
   0.01 mm if your calipers can.
4. Keep it out of the sun and away from heaters, and note `temperatureC`.
   TPU creeps much faster when warm.

`calibrate fit` adds a `creep` block to the card: `m`, the deflection the
line gives at 10 s and the block's modulus at 10 s over the card's
(`modulusFactor`). With the card saved, isolator tuning, creep sag and the
impact-rate stiffening of the `impact` block all use your measured rate.

## Part tests: the robot-arm wrist yoke

A part test checks the whole chain, not just the material: a finished part on
a fixture with a known weight, its measured deflection against verify's.
`examples/robot-arm/yoke_test.py` builds one for the wrist yoke printed from
The robot arm's `generative/print/robot-wrist-yoke-PETG-FDM-v3.stl`:

- `fixture-base.stl`: stands in for the J4 horn. A 25 mm plate gripped in a
  vise by its long edge, a 22 mm boss meeting the hub, four M2.5 pilot holes
  on the horn's bolt circle.
- `fixture-dummy.stl`: stands in for the J5 servo. Like the servo, it touches
  the yoke only at its eight screw bosses (pads with M2 pilot holes), and it
  has an eye on top for the weight.

With the plate upright in the vise, the yoke sticks out sideways and a
weight on the eye bends it the way the arm's reach does: a moment about the
J5 axis direction plus a force across it.

Prediction (PETG card, 400k-cell assembly; the same to 1% at 150k):

| | per kg on the eye |
| --- | --- |
| Dummy rotation | 1.13 mrad (a laser on the dummy moves its spot 3.4 mm on a wall 3 m away) |
| Eye drop | 0.069 mm (a dial indicator reads it; a ruler cannot) |
| Share of the rotation | yoke 74%, horn boss 11%, plate 15% |
| Yoke peak stress | 3.2 MPa, at the hub's edge |

Up to 4 kg stays under a third of the card's strength. Two things the fixture
design taught: a solid dummy bonded wherever it touched the yoke stiffened the
cradle about 3x (a real servo bears only on the bosses), and a 15 mm plate
gripped 55 mm out turned about as much as the yoke did.

The printed yoke predates the arm's repository at de445fd: its hub's underside sits about 2.5 mm
below the study's hub, solid over where the J4 horn disc goes. The base's boss
meets that underside, so the test runs on the part as printed.
