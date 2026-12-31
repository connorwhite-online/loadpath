# Bent sheet metal: designed from mounts and loads

Give the screws and what pulls on them; get back the lightest part found that holds and that a shop can cut and bend, as
a STEP solid and a flat pattern DXF. The method, its assumptions and what each was checked against are in the docstrings of
`loadpath/sheetmetal.py` and `loadpath/shell.py`; every shop figure carries its source (`sheetmetal.SOURCES`).

    python -m loadpath.sheetmetal examples/sheetmetal/electronics-tray.json --out out/

It needs the `step` extra. A search takes two to eight minutes on two to four cores.

## The spec

| Field | |
|---|---|
| `material` | `5052-h32` or `crs` (cold rolled steel, at the low end of its yield range) |
| `mounts` | `{id, at, normal, hole, washer}`: hole centre on the mating face, `normal` pointing out of the part at what is bolted there. One plane, or two |
| `supports` | ids of the mounts bolted to something fixed |
| `backed` | true if a hard flat face lies behind the whole supported panel, so the sheet can press on it |
| `bodies` | `{id, mounts, at}`: one stiff thing on several screws (a motor). Any other mount stands alone |
| `loadCases` | `{name, loads: [{on, at, force, moment}], acceleration}`, N, N mm, mm/s^2 |
| `safetyFactor`, `maxDeflection` | on yield, screw holes and buckling (default 1.5); mm, optional |
| `cover`, `cutouts`, `clear` | points a panel must reach; `{at, diameter}`; boxes `[[min], [max]]` the sheet must stay out of |
| `beads`, `openings` | false where a shop has no forming tool, or the panel must stay closed |
| `gauges`, `kFactor` | limit the stock thicknesses; the shop's own K |

It decides how the panels run (one flat, one fold, or a web with flanges), the gauge, which edges carry lips and how tall,
the bead pattern, and what is cut out of the middle. Bend radii come from the stock chart; reliefs, mitres and hole
clearances follow from the gauge. `--layout` judges one layout you choose with the same checks.

The DXF is in millimetres: `CUT` is the closed outline, openings and holes, `BEND_UP` and `BEND_DOWN` the bend centre lines,
`FORM` the outline of each bead, `NOTE` angle and radius. Confirm the K factor with the shop before cutting: a flat length
is only as good as its bend allowance.

## Three parts against conventional designs

Same checks, same clearances and same screws; each conventional design is in the thinnest stock gauge that passes
(run 2026-12-31, `examples/sheetmetal/`).

| Part | Designed | Conventional | Saved |
|---|---|---|---|
| Electronics tray, 5052-H32 | 114 g: 0.81 mm, four 5 to 6 mm lips, six beads 3.8 mm deep | 170 g: 1.02 mm, four 15 mm lips (261 g as a flat 2.06 mm plate) | 33% |
| Motor bracket, NEMA 17, steel | 57 g: 2.29 mm L with an opening | 60 g: plain 2.29 mm L | 5% |
| Shelf bracket, steel | 261 g: 2.29 mm web and flanges, lips, opened web | 349 g: the same shape plain, 2.67 mm | 25% |

- The tray carries a 1 kg Mini-ITX board at 10 g on four standoffs. Beads cost no metal and do most of the work.
- The motor bracket is governed by the sheet round its two base screws, which lips and beads do not reach, so a plain L is
  close to the best there is.
- The shelf bracket (10 kg on a 170 mm arm) cannot be a plain fold in any stock gauge: a fold is only as strong as one
  thickness. A web takes the load in its own plane.

The loads are assumptions, stated in the files; the parts have not been bent or tested.

## Limits

Two mounting planes at most; no hems, joggles, seams or welded corners; one web, so its flanges twist a little; openings
follow the panel's outline and are not a truss; springback, fatigue and the strength cold work adds are not modelled. The
bead height rests on necking strain from yield and ultimate, not on a formed sample.
