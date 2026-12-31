# Choosing how to make a part

One study in, one finished part per way of making it out, each held to the same loads, with what it costs at the quantity
you name and the quantity at which the cheapest way changes. The method is in the docstrings of `loadpath/explore.py`
(the routes), `loadpath/routes.py` (moulding and bent sheet) and `loadpath/costing.py` (prices, sources and errors).

    loadpath explore examples/explore/motor-bracket.json --methods mjf,cast,milled-3axis,moulded,sheet --quantity 100 --rank cost

Printed, cast and milled parts come from the optimizer with that method's limits. A moulded part is drawn and sized by
[moulded.py](MOULDED.md), a bent one by [sheetmetal.py](SHEETMETAL.md). `moulded` and `sheet` run only when named.

| In the report | |
|---|---|
| `routes` | mass, safety factor, unit cost, lead time and files, ranked |
| `cheapestFrom` | the cheapest route from each quantity up |
| `crossover` | the cheapest route at 1, 10, 100, 1000, 10000 and 100000 |
| `skipped` | the ways this study cannot be made, and why |

`explore.sheet` overrides what is read off the study for bent sheet (`{"backed": true}`: a flat face lies behind the
supported panel). `explore.costs` overrides any rate; `"overseas"` prices moulds and sheet at an overseas shop.

## Two parts, every way they can be made

US prices, 2026-12-31, each design verified against the same loads, bolts and keep-outs. "Without" is the cheapest route
when moulding and bent sheet are left out.

![The motor bracket and the bell crank, printed, milled, bent and moulded](images/explore.jpg)

`examples/explore/motor-bracket.json`, a motor mount with a belt load, safety factor 1.5 asked:

| Route | Mass | Safety factor | 10 off | 1000 off | 100000 off |
|---|---|---|---|---|---|
| Bent 5052 aluminium | 15.6 g | 2.34 | **$7.85** | **$5.49** | **$5.47** |
| Bent steel | 39.3 g | 1.61 | $7.98 | $5.60 | $5.58 |
| Printed PA12 (MJF) | 8.5 g | 7.58 | $17.46 | $17.46 | $17.46 |
| Milled 6061, 3 set-ups | 14.4 g | 6.76 | $46.12 | $14.93 | $14.62 |
| Cast A356 | 25.0 g | 2.83 | $145 | $56.10 | $55.21 |
| Moulded | refused: the pilot bore crosses the pull | | | | |
| Without | | | $17.46 | $14.93 | $14.62 |

Printed is cheapest for one, bent aluminium from 2.

The bell crank of [MOULDED.md](MOULDED.md):

| Route | Mass | Safety factor | 10 off | 1000 off | 100000 off |
|---|---|---|---|---|---|
| Moulded PA66-GF30 | 9.3 g | 3.02 | $882 | **$9.04** | **$0.31** |
| Printed PA12 (MJF) | 21.9 g | 4.27 | **$20.75** | $20.75 | $20.75 |
| Milled 6061, 2 set-ups | 22.1 g | 3.00 | $38.79 | $12.06 | $11.79 |
| Cast A356 | 23.5 g | 3.30 | $145 | $56.09 | $55.20 |
| Printed AlSi10Mg (LPBF) | 21.9 g | 3.04 | $166 | $151 | $151 |
| Bent sheet | refused: a pin runs through the part | | | | |
| Without | | | $20.75 | $12.06 | $11.79 |

Printed is cheapest up to 30, milled from 31, moulded from 740. The mould is nearly all of that last number, and mould
prices are good to about 20%, so read it as somewhere from 600 to 900.

A milled part is cut from the fewest sides that also open every bore. The motor bracket cut from the thinnest axis alone
needed four set-ups and a 6 mm cutter standing out 7.9 of its diameters, and weighed 27.5 g; cut along its motor bores it
needs three, and no cutter stands out more than 3.5. Over half of the old part, 5.7 of 10.2 cm³, was metal the
cutter could not reach from those two sides.

The 6.76 is read on 1.5 mm elements. On 1.0, 0.7 and 0.5 mm it reads 6.2, 5.8 and 3.8: the peak sits in the sharp inside
corner where the arm meets the motor's flat, which has no radius, so it keeps rising. Along the arm stress settles (28 to
30 MPa of 240), and so does the sag, 0.14 mm of the 0.5 allowed.

## How far to trust the prices

They rank ways of making a part. They are not quotes. Checked against published prices (read 2026-12-31):

| | Against | Miss |
|---|---|---|
| Moulded part, 10000 off | one housing in six resins, US | 30% low to 1% high |
| Mould | two US estimates; two moulds from a UK broker (overseas rates) | 21% low, 20% high; 8% low, 3% high |
| Bent sheet, US | six parts at 1, 100 and 1000 (fitted); a seventh, not fitted | 19% low to 39% high; 1% to 13% high |
| Bent sheet, overseas | one blank with 0 to 4 bends at 1 to 2500 (fitted) | within 9% |

The same part costs 2 to 4 times more in the US than overseas, which matters more than any of these.

## Limits

- A cutter stands out of its holder at most four of its own diameters (`milling.reach`), and only set-ups along the
  study's axes are counted: a slanted bore is named in the report but not priced.
- One mould cavity, and laser and press brake only. Above some tens of thousands a multi-cavity mould or a stamping die
  is cheaper than either figure here.
- Freight, duty, finishing, inserts, inspection and mould changes are not priced, nor the forming tool for beads.
- Bent sheet is designed from screws. A study that pushes on a bare face, or seats a pin or bearing through the part, is
  refused.
- The moulded nylon is judged on its short-term strength, like the other routes; a load that stays needs a larger
  safety factor ([MOULDED.md](MOULDED.md)).
