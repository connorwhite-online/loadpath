# Injection-moulded parts from their loads

`loadpath.moulded` turns a study (a design space, bores, loads, a resin) into a part a straight-pull mould can make: one
even wall, a skirt, ribs and bosses at sound ratios, draft, a parting line, and a visible face with nothing on it. It
writes a STEP file with true faces and a report.

```
python -m loadpath.moulded study.json --resin nylon --pull z --out out
```

`out/part.step` is the part in the study's own frame. `out/report.json` has the mass, each load case's use of its limit
(under 1 passes), the parting height and every finding of the moulding rules (`loadpath.dfm_process`). The exit code is
0 only when the strength check passes and no moulding limit is broken.

## What it draws

| Family | When | Shape |
|---|---|---|
| Lever | every load and support is a bore along the pull | the wall at half height, a skirt both sides of it round the bores, parted at the middle of the wall; the search sets the wall, the height and how far each side bends in or out |
| Cover | a load on the visible face | a wall with a skirt and screw bosses, parted at the rim; the search picks ribs from a square net, so they only meet in plain crossings that do not sink, and sets the wall |

A lever with its wall on one face bends about a shear centre that is off the load, so it twists. The robot arm link moved
1.22 mm that way and 0.39 mm with the wall in the middle, at the same mass.

## How it decides

1. A quick model (`wallfem`, quadratic cut cells) reads mass, stress and deflection, with exact slopes for every size.
   Ribs get a height each; half a height gives an eighth of the stiffness, so they end up whole or gone.
2. The exact solid is checked on tetrahedra (`crosscheck`). Only this check decides whether the part passes. What it
   reads corrects the quick model and the search runs again.
3. The written STEP is judged by the moulding rules.

The tetrahedra must fit the rib tips. With 1.4 mm elements a cover with 1.45 mm rib tips read 1.6 times the stress it
does with 1.0 mm elements, so the size now follows the thinnest rib or boss wall. `report.json` gives it as `element`; on
a small machine it is coarsened to fit memory, and a coarse mesh reads such a part as weaker than it is.

## Results

![A bell crank, an arm link and two covers](images/moulded.jpg)

Every mass below passes the tetrahedra check, and every designed part has no broken moulding limit. "Use" is the worst
load case over what is allowed. Run 2026-12-31.

| Part | Conventional design | Designed here |
|---|---|---|
| Bell crank, PA66-GF30, safety factor 3 | plain skirt and wall, straight sides: 11.56 g (use 0.95); with a rib grid: 12.82 g (0.97) | **9.85 g** (0.92) |
| Robot arm link, PA66-GF30, 0.5 mm stiffness limit | plain: 29.06 g (0.97); with crossed ribs: 36.42 g (0.95) | **27.71 g** (0.99) |
| Product cover, ABS, 250 N at its middle, safety factor 2 | 5 x 7 rib grid: 59.59 g (1.00); 7 x 9: 59.25 g (0.97) | **49.35 g** (0.98) |
| The same cover, 250 N at its middle, a side, an end or near a corner | 5 x 7: 59.97 g (0.98); 7 x 9: 59.23 g (0.97) | **58.09 g** (0.95) |

What that says:

- Ribs cost both levers weight. The plain section with its wall in the middle is the strong conventional design, and the
  arm link is only 5 % under it because its wall is already as thin as nylon fills.
- Choosing ribs saves 17 % of the cover when the load has one place. When a hand may push anywhere, a regular grid is
  within 2 % of the best found, which is inside the scatter of the stress reading. Draw the grid.
- The stress reading moves by up to about 15 % with the mesh, so differences of a few per cent are not a result.

The conventional designs use this drawing too (same draft, ratios, fillets and resin limits) with the wall sized the same
way; they differ in the layout. The bell crank and arm link are the repo's eval cases with the material changed to
conditioned PA66-GF30 (E 7200 MPa, 130 MPa, BASF Ultramid A3WG6 datasheet, 01/2024). The cover's outline and screws are
those of the Ubo Pod bottom cover (CERN-OHL-S-2.0); its 8 mm depth, rim seat and 2 mm deflection limit are assumed. Its
resin is Cycolac MG47 (E 2370 MPa, yield 47 MPa). The load is the 250 N steady force test of IEC 62368-1 Annex T.5; the
30 mm contact is as test-tool makers describe it, not read in the standard. All read 2026-12-31.

## Limits

- One box design space; bores right through, along the pull. No side cores, so the arm link's cable channel, which
  crosses the pull, was left out of all its designs.
- All ribs of a cover have one height, up to the rim.
- A fillet of a quarter of the wall at every rib's foot is assumed, not sourced.
- Strength is short-term. Ticona's *Designing With Plastic* (table 7.01, read 2026-12-31) allows 25 to 50 % of the
  datasheet strength for a load that is not critical and comes and goes, and less for one that stays: set the safety
  factor to suit. Fibre direction, weld lines, warp, creep and sink depth are not modelled.
- Nothing here has been moulded and measured.
