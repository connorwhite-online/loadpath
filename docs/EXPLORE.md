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

- One mould cavity, and laser and press brake only. Above some tens of thousands a multi-cavity mould or a stamping die
  is cheaper than either figure here.
- Freight, duty, finishing, inserts, inspection and mould changes are not priced, nor the forming tool for beads.
- Bent sheet is designed from screws. A study that pushes on a bare face, or seats a pin or bearing through the part, is
  refused.
- The moulded nylon is judged on its short-term strength, like the other routes; a load that stays needs a larger
  safety factor ([MOULDED.md](MOULDED.md)).
