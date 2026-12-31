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

## The report

- `mean`: the nominal gap plus the biases. `worst.range` ignores groups, so it bounds the gap whatever moves together.
- `rss.range`: the mean plus or minus the root sum square. `monteCarlo.outside` is the share of assemblies outside the limits, with its sampling error `outsideError` (when none were seen, the 95% upper bound).
- `contributors`: ranked by `varianceShare`, which adds to 1; one in a group can be negative, when it cancels others.
- `moveNominal`: how far to move the nominal gap for it to hold, `rss` and `worst`; `null` means the band is wider than the limits and only tighter tolerances help.
- Exit code 0 when it passes or no limits are given, 1 when it does not, 2 for a bad chain.

From Python: `loadpath.tolstack.stack_up(chain)`.

## What it was checked against

Closed forms, in `tests/test_tolstack.py`: worst case and RSS by hand, the triangular sum of two uniform dimensions, the normal tail, and grouped dimensions that add and cancel. Closed forms agree to rounding and Monte Carlo within four standard errors. It has not been checked against measured assemblies. The chain is linear and the parts are rigid.
