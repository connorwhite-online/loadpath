# Interior reviews

What an engineer sees when loadpath's interiors are cut open next to the maker's own, for real products with exact parts.
Written before reading the score ([INTERIOR.md](INTERIOR.md)); where the two disagree, the score has a defect.

```
python -m loadpath.evals.interiors NAME OUT_DIR              # the brief, the parts, the maker's interior
python -m loadpath.evals.interiors NAME OUT_DIR --as-built   # components fixed where the maker put them
python -m loadpath.evals.interiors.cutaway OUT.png y=8 + "title|parts.stl,..|components.stl,.." ...   # same cut, same camera
```

| product | size, mm | maker's housing | share of the volume it fills | maker's own score |
|---|---|---|---|---|
| `tinywatch` smartwatch | 37 x 49 x 12.5 | printed front and back, 8.1 g | 38% | 50 of 51 |
| `multisensor` room sensor | 55 x 62 x 40 | printed front and back, 35 g | 22% | 28 of 29 |
| `omi` pendant | 25 round, 12 | two milled cups and a resin frame | 45% | 57 of 59 |
| `ubo` Raspberry Pi computer | 99 x 130 x 51 | milled frame, printed cover and ring | | |

The masses take PETG at 1.27 g/cm³. Sources, licences and every assumption are in each product's module.

## What the makers do that loadpath does not yet

- **One part does the holding.** The pendant's frame touches the cell all round, carries it on a ledge, and clamps the bare
  rim of the board. The outside is only a skin. ![pendant](images/interiors/pendant-maker.png)
- **They close with little.** A 1.5 mm hook and two M2 screws (watch), a snap groove (pendant), corner posts (room sensor).
- **They leave 0.1 to 0.3 mm** where the case itself locates a part.
- **They are not perfect.** Both sockets sit deeper than a USB-C plug's housing allows, and the room sensor's hangs from
  its board alone.

## 2026-12-31, before the interior fixes

| product | what is wrong, by eye | issue |
|---|---|---|
| sensor puck | board gripped at its socket end only, 28 mm hanging; cell touched on one side; motor touched on top only; one lump up to 13 mm thick does the holding; 15 to 20 mm of void either side | #165, #166 |
| watch | back half solid: 10.7 g for the maker's 3.3 g; lip 5 mm wide; nothing joins the halves | #173, #174, #178 |
| pendant | 98% of the lower half fixed before design; cell held from above only; seat presses on the microphones; nothing joins the halves; cell refused at the maker's own position | #173, #175, #178 |
| room sensor | board refused at the maker's own position; a lens through a second opening cannot be placed; torn lip | #174, #175 |

![watch](images/interiors/watch-solid-back.png)
![pendant, fixed cells](images/interiors/pendant-locked.png)
