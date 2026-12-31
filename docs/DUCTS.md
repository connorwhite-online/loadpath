# Ducts from their ports

Give the two ends, the flow and the process; get the passage that loses the least pressure between them, its wall
as a closed mesh, the pressure it needs and whether it prints.

```json
{"ports": [{"center": [0, 0, 0], "direction": [0, 0, -1], "diameter": 40},
           {"center": [160, 0, 120], "direction": [1, 0, 0], "diameter": 40}],
 "flow": 600, "medium": "air", "process": "fdm"}
```

```
loadpath duct elbow.json --out elbow.stl            # add --solve under Re 2300
```

`direction` points out of the duct; the first port is the inlet; `flow` is L/min. A port is round (`diameter`) or
rectangular (`size` [width, height] and `across`, the way the width runs). Optional: `wall` (mm), `keepOut` and
`envelope` (study shapes), `clearance`, `roughness` (mm; a printed wall is not smooth, so give it if you know it),
`entry` (`uniform`, `developed`, `sharp`), `build`. From Python: `duct.design(spec)`, `duct.check(d)`,
`duct.solve_laminar(d)`, and `duct.rate(path, area, flow)` for a duct you drew yourself.

What picks the shape, and the models behind the pressure, are in the docstring of `loadpath/duct.py`. Sections stay
round between round ports. In FDM, resin or powder-bed metal the crown of a stretch too level and too wide to close
unsupported rises to the lowest smooth top that builds. Supports on the outside are a cost the report states, not a
failure.

## The numbers

`totalPressureLoss` is what the duct takes. `staticPressureDrop` is the difference in gauge pressure between its
ends. A fan blowing through it into a room supplies `totalPressureLoss + exitVelocityPressure`. `settlingAfter` is a
laminar flow's leftover swirl, spent in whatever pipe follows.

## Checked against

Bends in turbulent flow, 90 degrees, smooth, friction along them included. Miller's values are his chart as fitted
in the open-source `fluids` package (read 2026-12-31), Ours is `rate` on the arc (Ito's tests):

| R/D | Re | Ours (Ito) | Miller | Difference |
|---|---|---|---|---|
| 1 | 1e5 | 0.294 | 0.308 | -5% |
| 1.5 | 2e4 / 1e5 | 0.298 / 0.227 | 0.331 / 0.245 | -10% / -7% |
| 2 | 2e4 / 1e5 | 0.269 / 0.205 | 0.287 / 0.219 | -6% / -6% |
| 3 | 2e4 / 1e5 | 0.265 / 0.202 | 0.276 / 0.210 | -4% / -4% |
| 5 | 2e4 / 1e5 | 0.317 / 0.241 | 0.336 / 0.256 | -6% / -6% |

At R/D 1 and Re 2e4 the two differ by 16%, and at 45 degrees Ito reads 14 to 57% over Miller: the published sources
do not agree there, so a rating cannot be better than that. Cones of 15 and 20 degrees (40 to 60 mm) are within 15%
of Miller's. Friction in laminar rectangles is within 5% of Shah & London's exact values.

Whole designed ducts in laminar flow, against `airflow.solve` at 14 voxels across:

| Duct (10 mm bore unless said) | Re | Rated / solved |
|---|---|---|
| Elbow | 50, 200, 400 | 0.90, 1.04, 1.08 |
| Offset by two diameters | 200 | 0.99 |
| Turn out of plane | 200 | 1.01 |
| 12 to 9 mm round a bend | 200 | 1.04 |
| 14 x 8 mm rectangle to round, round a bend | 200 | 1.06 |
| Straight, 10 to 13 mm | 200 | 1.08 |
| Straight, 10 to 15 mm | 200, 400 | 1.10, 0.97 |
| 10 to 14 mm round a bend | 50, 200 | 0.88, 0.92 |

The bend's end loss was fitted on plain arcs, none of them in this table. The allowance for a laminar widening is
rougher: its one constant was chosen with some of the last three rows in view. The solver's walls are stairs, which
adds up to 15% friction in a creeping bend on this grid; that is the likely part of the 0.88 and 0.90.

## What it covers

- Re 25 to 400 is checked by the solver. To 2300 the laminar models run on unchecked, 2300 to 4000 is a blend, and
  over 4000 the published tests carry it alone. Ito's bends are Re 2e4 to 4e5: below that they are extrapolated.
- **No turbulent duct has been solved.** `flow.network_flow` is not a check: on 14 voxels across, a straight pipe at
  Re 1000 read five times 64/Re, and at Re 200 25% over (default settings, 2026-12-31).
- Everything in `flags` is outside a model's own range, or a pair of bends with no published coefficient.
- Not covered: branches, flanges and sleeves, noise, leakage. No real ducted part with a clear licence was found to
  test on (2026-12-31), and nothing here has been measured on a print.
