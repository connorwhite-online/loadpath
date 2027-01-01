# Tolerance stack-up

A gap between parts is the sum of several dimensions, and each comes out a little off. `loadpath tolstack chain.json` says what the gap comes out as: at worst case, by root sum square (RSS) and by Monte Carlo, with the dimensions that move it most ranked. One hole against one mating part is a fit, not a chain: give the keep-out a `fit` ([loadpath/README.md](../loadpath/README.md)).

## A real chain

The gear module of the Open BVM ventilator (whpthomas/open_bvm_ventilator, GPL-3.0, `openbvm-planetary-gear` in the shared set) has a loose hex link between its two planet carriers. If the parts between the carriers come out short, the link is squeezed and holds the stages apart. The chain walks from the lower carrier's face, up through the parts that hold the carriers apart, and back down the link:

```json
{
  "name": "hex link end play",
  "assembly": "openbvm-planetary-gear.step",
  "axis": "z",
  "gap": {"min": 0},
  "defaults": {"process": "fdm", "material": "pla"},
  "links": [
    {"id": "lower carrier boss", "part": "Planet Output", "planes": [-30.5, -27]},
    {"id": "lower cover pocket", "part": "Planetary Gear Module", "planes": [-27, -20]},
    {"id": "ring spacer", "part": "Ring Spacer", "planes": [-20, 0]},
    {"id": "upper cover shoulder", "part": "Planetary Gear Module", "planes": [0, 3]},
    {"id": "upper carrier pocket", "part": "Planet Sun Link", "planes": [3, -2]},
    {"id": "hex link", "part": "Hex Link", "planes": [-2, -30]}
  ]
}
```

All 12 faces are checked against the STEP. The drawn end play is 0.50 mm. With every length at +-0.3 mm (the typical accuracy of printed PLA):

| Reading | End play, mm | Holds? |
| --- | --- | --- |
| Worst case | -1.30 to 2.30 | no |
| RSS | -0.23 to 1.23 | no |
| Monte Carlo, 200,000 assemblies | 2.0% (closed form 2.1%) squeeze the link | |

All six dimensions share one tolerance, so they rank equal (1/6 of the variance each). A link 0.24 mm shorter holds by RSS, 1.30 mm shorter at worst case (`moveNominal`).

What this leaves out: the axial play of the 608 bearings the carriers hang on (it adds to the spread, and the file gives no value), and the plastic parts bending under the screws. The material is an assumption: the project prints its parts and the file does not say in what; PLA, PETG, ABS and ASA have the same figure. No assembly was measured.

## The chain

| Field | Meaning |
| --- | --- |
| `links` | The dimensions, each `id`, a size and a tolerance. |
| `gap` | `min` and `max` limits, mm; either may be left out. |
| `goal` | What `passes` reads: `rss` (default) or `worst`. |
| `defaults` | Tolerance fields for links that give none of their own. |
| `assembly`, `axis` | A STEP assembly whose flat faces the `planes` are checked against, and the direction they are measured along. Needs `loadpath[step]`. |
| `samples`, `seed` | Monte Carlo size (200000) and seed (0). |

A link's size is given one of two ways:

- `planes: [from, to]`: coordinates along the axis, walked face to face. The size and sign follow, each link must start where the last one ended (a jump means a dimension was left out), and with an `assembly` and a `part` both faces must exist on that part. Walk from one side of the gap to the other so that a positive sum is an open gap.
- `nominal` with `direction` 1 (opens the gap) or -1 (closes it), and `sensitivity` where the gap moves by other than 1 mm per mm: 0.5 for a diameter that acts by its radius, the lever arm for an angle in radians.

And its tolerance one of three ways. The report repeats where each number came from as `source`.

| Field | Value used |
| --- | --- |
| `tol` | Yours: `0.1` is +-0.1 mm, `[-0.12, 0]` is a lower and upper deviation. Name its `source` (a drawing, a datasheet, a measurement); the report flags one with none. |
| `standard` | `ISO 2768-f`, `-m` or `-c` (ISO 2768-1:1989, linear dimensions), or `IT5` to `IT11` (ISO 286, centred on the nominal). |
| `process` | With `feature: "hole"`: the process's hole bias and band from `loadpath/fits.py`, or a calibrated card's; `orientation` is the hole's axis to the build direction (`along`, `across`). With `feature: "length"` (default): the typical accuracy of the `material` by that process (`loadpath/dfm_reference.py`), ISO 2768-m if `milled`, about ISO 8062 CT9 if `cast`. A process and material with no sourced value is an error. |

`distribution` is `normal` (default, the tolerance three standard deviations; `cp` changes that), `uniform` or `triangular`. Links with the same `group` move together, as lengths off one printer with a scale error do: opposite sides of the gap then cancel, the same side adds. RSS without groups assumes every dimension varies on its own, which is the usual way it reads too well.

## A whole product

`loadpath tolstack PRODUCT` (a folder or file as in [INTERIOR.md](INTERIOR.md)) writes the chains itself, from the shapes: every place a board, cell, display or connector has a stop on both sides, every place two printed halves close on one, and every port against each edge of its opening. From Python: `loadpath.interiorfits.product_fits(product)`.

- **Seat**: one printed dimension less one of the component. **Closure**: its two stops are in different printed parts, so both parts' errors count.
- **Port**: the opening and the port's place on its board, after the board has gone as far that way as it can. `reach` finds how far, over every slide and turn its stops allow at once, from the room at every point of the board. Where the board sits in one half and the opening is in the other, the play of the lip between them (or of the screws, when `held` gives their size) is used up too; with neither, the row is `unmeasured`. A plug whose size is known (USB-C, USB-A, Micro-B) stands for its socket: it is what has to go through.
- Printed faces take the published accuracy of their material and process, or the part's `accuracy`. A soft material (TPU) has none that means a gap, so those rows are `unmeasured` until you give one. Components take their `tolerance`, or their kind's:

| Kind | +- mm | From |
| --- | --- | --- |
| Routed board | 0.2 outline; thickness 10%, 0.1 under 1 mm | JLCPCB |
| Pouch cell | 0.5 across, 0.3 through, 1.0 along; plus room to swell | LiPol LPHD5026053 drawing |
| Cylindrical cell | 0.2 | EVE ICR18650-26V |
| LCD, OLED module | 0.2, 0.3 | ZJY200S0800TG01, Crystalfontz and Raystar |
| Anything else | 0.2, a routed board's, and the row says it was `assumed` | |

- `verdict`, at the worst case of [FIT.md](FIT.md): `holds` when a chain of two tolerances still fits with both at their limits, or one of three or more by root sum square (`read` says which); `tight` when it does not, but runs out in up to one product in six (`short`), or in more where a screw, snap or glue pulls it together; `fails` beyond that. `left` is what remains, `most` the dimension that uses up most of the gap, `add` the mm to add. Exit code 1 when any gap fails.
- `loadpath interior` reads the same chains: they are in its `clearance` and `openings` rows, where `tight` is a warning.

Printed walls also grow into a gap, so it comes out smaller than drawn. Each row takes that off before judging (`closes`): half the process's hole bias a face, from `fits.HOLES` or the process's own `holeBias`, 0.15 mm for a whole SLS gap, 0.20 mm for FDM walls and 0.35 mm between an FDM floor and roof. These are design-guide figures for holes, assumed to hold for pockets.

The one-in-six line is the interior grade's ([INTERIOR.md](INTERIOR.md), which does not take the bias off). Products as published, with the material and process each brief names:

| Product | Holds | Tight | Fails | What fails, or is lightest |
| --- | --- | --- | --- | --- |
| Omi | 1 | 25 | 1 | battery between the resin frame and the cover, 0.10 mm: runs out in 22% |
| Multisensor | 1 | 6 | 2 | board along x and y, 0.31 mm in PETG: 18% and 17% |
| Tiny watch | 6 | 7 | 8 | three printed buttons, 0.14 to 0.23 mm in PETG: 18 to 59% |
| Ubo Pod | 1 | 0 | 2 | Pi along y and z, no play in its milled slots. The Pi is boxes from its drawing, so this may be the model; its Ethernet port is `unmeasured` (the whole board stands for the connector) |
| Raspberry Pi 3 case | 0 | 1 | 6 | the Pi end to end and side to side, and its HDMI hole. The Pi is boxes from its drawing, and the file does not say the four screws hold it, so it is read as free to lift 2 mm |
| Sensor puck, ours, 67 mm (2026-12-31, 67-v5) | 6 | 7 | 0 | seats drawn to the worst sizes: the board and the motor want 0 to 0.04 mm more at the limits, the taped cell 0.22 mm; the plug toward the cover is 0.11 mm short |

These products were built, so where they fail the bias or the accuracy is probably pessimistic for a small pocket off a tuned printer; no pocket was measured to say. A calibrated card's `holeBias` replaces the figure. `tight` is a warning, not a mark to design to: `seat_play` and `side_gap` in `loadpath/interiorfits.py` size a new seat so the part goes in with both sizes at their limits, since a part that jams costs more than one that moves 0.1 mm. The play stops at the rattle limit (twice the RSS, read as drawn), unless the part is taped, glued or on foam, and at the room the layout has there. Where no layout is found that way it is laid out again with the RSS gap, and the row then reads `tight` with its share. The gaps are as made; a drawing adds the bias.

Not counted: a printed part's warp, and a component that shifts because the one beside it does.

## The report

- `mean`: the nominal gap plus the biases. `worst.range` ignores groups, so it bounds the gap whatever moves together.
- `rss.range`: the mean plus or minus the root sum square. `monteCarlo.outside` is the share of assemblies outside the limits, with its sampling error `outsideError` (when none were seen, the 95% upper bound).
- `contributors`: ranked by `varianceShare`, which adds to 1; one in a group can be negative, when it cancels others.
- `moveNominal`: how far to move the nominal gap for it to hold, `rss` and `worst`; `null` means the band is wider than the limits and only tighter tolerances help.
- Exit code 0 when it passes or no limits are given, 1 when it does not, 2 for a bad chain.

From Python: `loadpath.tolstack.stack_up(chain)`.

## What it was checked against

Closed forms, in `tests/test_tolstack.py`: worst case and RSS by hand, the triangular sum of two uniform dimensions, the normal tail, and grouped dimensions that add and cancel. Closed forms agree to rounding and Monte Carlo within four standard errors. It has not been checked against measured assemblies. The chain is linear and the parts are rigid. The product reading is checked in `tests/test_interiorfits.py` on boxes whose play and offsets are known, and against a count: 1,000 trays per design, with sizes drawn at random inside their tolerances and the board put at its worst place and angle by plain geometry. Six designs, 12 rows: no row that holds had one that jams or misses, and every row that fails did in over 5%.
