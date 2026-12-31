# Shop drawings from a STEP

`loadpath drawing part.step --out drawing.svg` writes a dimensioned sheet: three views (a fourth when a hole can
only be read from another side), up to four sections, hole callouts, positions from datum faces, notes and a title
block. It comes out three ways: `drawing.svg` to read or print, `drawing.dxf` with the geometry at 1:1 in mm and
real DIMENSION entities, and `drawing.json` with every number and what it measures.

![Drawing of the SO-101 under arm](images/drawing/so101-under-arm.svg)

*SO-101 under arm, from the [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) STEP (Apache-2.0).*

```
pip install "loadpath[step]"
loadpath drawing part.step --out drawing.svg --spec order.json --grade
loadpath drawing part.step --out drawing.svg --study study.json --grade
```

`--projection first` gives first angle, `--sheet` and `--scale` override the smallest sheet and largest scale that
read. `--grade` checks the result against the STEP and exits 1 if a number is off or a hole is missing.

A file with several bodies gives a sheet for each different part, `drawing-01-<part>`, and `drawing-assembly` with
item numbers, a parts list and a section. `--buy "M8*"` lists a part as bought and gives it no sheet, `--part` draws
one, and `--together` draws them all as if they were one.

## What a STEP does not say

A STEP holds sizes and nothing about how true they must be. The spec, or the part's study, adds that:

```json
{
  "process": "milled", "material": "6061-T6",
  "mount": {"face": [70, 40, 0]},
  "holes": [
    {"at": [40, 30, 15], "fit": "slip", "mate": 5},
    {"at": [12, 10, 5], "bolt": "M6", "otherPart": "clearance"},
    {"diameter": 3.3, "thread": "M4", "depth": 6}
  ],
  "chains": ["lid-gap.json"]
}
```

`at` is any point on the hole's axis; `diameter` means every hole of that size. A chain is a tolerance stack-up as in
[TOLERANCES.md](TOLERANCES.md), whose links name the `part` they are on. For a file of several parts, `parts` holds
what differs, by name, and `buy` lists what is bought. `finish`, `tolerance`, `edges` and `notes` are printed as
given. A study fills the same in from its fits, fasteners and supports.

Every tolerance on the sheet has a mark, and a table on the sheet says what it rests on:

| Mark | Means | Comes from |
|---|---|---|
| C | calculated | a fit's limits (ISO 286 for metal, the house windows for plastic); a bolt hole's position zone from the screw's clearance; a length in a stack-up, tightened until the gap holds |
| G | given | the spec or study says so; not checked |
| S | shop default | nobody asked: what the process holds anyway (ISO 2768-m and Ra 3.2 machined, typical accuracy printed, about ISO 8062 CT9 cast) |

- **Datums** come from the mounting when it is known: the face it sits on is A, and a bore that locates a mating part
  is the zero of the two directions across it. Clearance holes locate nothing. The notes give the reason.
- **OPEN BEFORE ORDERING** lists what nobody said: material, process, how it mounts, a hole the size of a tap drill.
  **CHECK BEFORE ORDERING** lists what does not add up, such as a length that has to be truer than the process
  usually holds.
- **Threads modelled in the solid** are drawn as plain holes at the minor diameter, with the major diameter and pitch
  read off the helix.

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

It works every C tolerance out again from what is printed: the fit from ISO 286, the position zone from the screw's
clearance, and each chain by running the stack-up on the sheets' own numbers. A tolerance with no mark fails.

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
| esphome-multisensor-back | A3 1:1 | 52 | 0.0001 | 6 | 0 | pass |
| framework-13-hinge-right | A2 2:1 | 48 | 0.0056 | 23 | 5 | fail |
| nakuja-rocket-airframe | A3 1:5 | 9 | 0.0000 | 2 | 0 | pass |
| nist-ctc-01 | A3 1:10 | 51 | 0.0044 | 11 | 0 | pass |
| nist-ctc-04 | A0 1:2 | 238 | 0.0050 | 89 | 0 | pass |
| nist-ftc-08 | A2 1:2 | 77 | 0.0050 | 22 | 0 | pass |
| poseidon-pump-carriage | A3 1:1 | 69 | 0.0000 | 10 | 0 | pass |
| recamera-gimbal-middleframe | A3 1:1 | 68 | 0.0048 | 10 | 0 | pass |
| so-arm-4040-base-mount | A3 1:1 | 32 | 0.0049 | 5 | 0 | pass |
| syringepump-carriage | A3 1:1 | 68 | 0.0000 | 14 | 0 | pass |
| voron-trident-umbilical-front | A4 1:2 | 32 | 0.0000 | 5 | 0 | pass |

The rules were written while looking at the first six. The other 14 were first drawn afterwards, and they led to
fixes in both the drawing and the grader, so they are not a blind test any more. The two fails are files of several
bodies, drawn here with `--together`, where pins fill bores and one body's hole runs into the next. Part by part both
pass:

| File | Parts drawn | Pieces | Numbers checked | Worst error (mm) | |
|---|---|---|---|---|---|
| framework-13-hinge-right | 6 | 7 | 143 | 0.0049 | pass |
| duck-stand | 5 | 10 | 134 | 0.0050 | pass |
| openbvm-planetary-gear | 6 and 6 bought | 27 | 226 | 0.0050 | pass |

The gearbox (GPL-3.0, [open_bvm_ventilator](https://github.com/whpthomas/open_bvm_ventilator)) also carries the hex-link chain of TOLERANCES.md. Its six
lengths come out at ±0.20 mm, so the gap holds, and each of those sheets says that is tighter than the ±0.30 typical
of printed PLA. Its threads are faces the CAD kernel itself calls invalid, which is why they are drawn as plain holes.

## Limits

- Position is given as a zone in the hole's callout, not in a feature control frame. There is no flatness,
  squareness, profile or runout, and nothing tells you that a face needs one.
- A chain shares its tolerance out in proportion to what each process holds, not by what each part costs.
- A bolt's own maximum is taken as its nominal size, and a fit's mating part as exactly its nominal size.
- Two parts with different names are two sheets even when they are the same shape. External threads that are
  modelled get no callout.
- STEP input only. A mesh has no exact holes or faces.
- Small text such as the tags on crowded holes can sit on a line. No shop has quoted from one of these sheets yet.
