# Shop drawings from a STEP

`loadpath drawing part.step --out drawing.svg` writes a dimensioned sheet: three views (a fourth when a hole can
only be read from another side), up to four sections, hole callouts, positions from datum faces, notes and a title
block. It comes out three ways: `drawing.svg` to read or print, `drawing.dxf` with the geometry at 1:1 in mm and
real DIMENSION entities, and `drawing.json` with every number and what it measures.

![Drawing of the SO-101 under arm](images/drawing/so101-under-arm.svg)

*SO-101 under arm, from the [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) STEP (Apache-2.0).*

```
pip install "loadpath[step]"
loadpath drawing part.step --out drawing.svg --material "6061-T6" --tolerance "ISO 2768-mK" --grade
```

`--projection first` gives first angle, `--sheet` and `--scale` override the smallest sheet and largest scale that
read. `--grade` checks the result against the STEP and exits 1 if a number is off or a hole is missing.

## What gets a dimension

A machinist reads hole sizes, depths and positions from a face the part can sit on, not the length of every edge.

- **Holes:** round walls of more than half a turn. Coaxial steps are one callout (THRU, DEEP, CBORE, CSK). A hole
  whose mouth is on a curve or slope has no single depth, so its floor is placed from a datum instead.
- **Datums:** in each direction, the level with the most flat area that nothing stands in front of. With no such
  face it is the axis of the largest round, then the end of the part. The notes say which.
- **Levels:** flat faces of at least 1% of the surface. **Radii:** ones under 0.1% of the surface go in a note.
- **The rest** is governed by the STEP, which the sheet names by its hash.

## How it was checked

The grader reads the DXF back and compares every printed number, rounding included, with the STEP file's own text,
using a parser that shares no code with the drawing. It also looks for every hole in the text and every bore
`cadimport` names. A pass is no number off by 0.01 mm or more and no hole missing. Tests change a sheet on purpose
and check that it then fails.

Results on 2026-12-31. Printing to two decimals alone allows an error of 0.005 mm.

| Part | Sheet | Numbers checked | Worst error (mm) | Holes in the text | Bores missing | |
|---|---|---|---|---|---|---|
| so101-rotation-pitch | A2 1:1 | 85 | 0.0010 | 21 | 0 | pass |
| so101-under-arm | A2 1:1 | 68 | 0.0003 | 14 | 0 | pass |
| so101-base | A2 1:1 | 60 | 0.0050 | 16 | 0 | pass |
| so101-upper-arm | A2 1:1 | 70 | 0.0050 | 18 | 0 | pass |
| so101-wrist-roll-pitch | A3 1:1 | 64 | 0.0027 | 13 | 0 | pass |
| flipper-zero-body | A3 1:1 | 42 | 0.0046 | 13 | 0 | pass |
| amazinghand-proximal | A2 1:1 | 41 | 0.0050 | 8 | 0 | pass |
| amazinghand-r-wrist-interface | A3 1:1 | 132 | 0.0049 | 36 | 0 | pass |
| duck-stand | A1 1:2 | 129 | 0.0050 | 51 | 2 | fail |
| esphome-multisensor-back | A4 1:2 | 52 | 0.0001 | 6 | 0 | pass |
| framework-13-hinge-right | A2 2:1 | 48 | 0.0056 | 23 | 5 | fail |
| nakuja-rocket-airframe | A4 1:10 | 9 | 0.0000 | 2 | 0 | pass |
| nist-ctc-01 | A3 1:10 | 51 | 0.0044 | 11 | 0 | pass |
| nist-ctc-04 | A0 1:2 | 238 | 0.0050 | 89 | 0 | pass |
| nist-ftc-08 | A2 1:2 | 77 | 0.0050 | 22 | 0 | pass |
| poseidon-pump-carriage | A3 1:1 | 69 | 0.0000 | 10 | 0 | pass |
| recamera-gimbal-middleframe | A3 2:1 | 66 | 0.0020 | 10 | 0 | pass |
| so-arm-4040-base-mount | A3 1:1 | 32 | 0.0049 | 5 | 0 | pass |
| syringepump-carriage | A3 1:1 | 68 | 0.0000 | 14 | 0 | pass |
| voron-trident-umbilical-front | A4 1:1 | 32 | 0.0000 | 5 | 0 | pass |

The rules were written while looking at the first six. The other 14 were first drawn afterwards, and they led to
fixes in both the drawing and the grader, so they are not a blind test any more. The two
fails are files of several bodies. `framework-13-hinge-right` is an assembly with pins inside its bores, and five
round walls around those pins are not called out. `duck-stand` has every hole on the sheet, but `cadimport` joins the bores of
two bodies 0.07 degrees apart into one and names its axis 0.012 mm from the hole's own.
Export each part alone; a sheet made from several bodies says so in its notes.

## Limits

- No tolerances, fits, GD&T, threads or surface finish. The geometry in a STEP does not hold them, so none are made
  up, and the title block says when none were given.
- STEP input only. A mesh has no exact holes or faces.
- Small text such as the tags on crowded holes can sit on a line. No shop has quoted from one of these sheets yet.
