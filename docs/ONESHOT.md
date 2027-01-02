# One render in, a finished product out

`loadpath.oneshot` takes one product picture, one known length, the corners of each opening and a list of real components, and tries to
hand back a finished product: exterior STEP, a closure, the parts held inside, printable halves and a pass or fail for each question.
The brief's format is in the module's docstring.

```
python -m loadpath.evals.oneshot NAME OUT              # tinywatch, multisensor, omi, ubo, or our own puck; about 20 minutes to an hour
python -m loadpath.evals.oneshot NAME OUT --exterior   # the outside alone, about 2 minutes
python -m loadpath.evals.oneshot NAME OUT --dims       # the brief gives width and height as well as the length
```

Each run writes `OUT/result/look.png`: the render, the result from the same camera, taken apart, and each half looked into;
`edges.png` beside it is a close-up of every opening, snap pocket and hook. The
`One render to product` workflow runs one product a runner; two side by side do not fit 16 GB.

The products are openly licensed designs with their makers' own components (the set in [INTERIOR-REVIEWS](INTERIOR-REVIEWS.md)). The
maker's housing is rendered once, and the result is scored against that housing, which loadpath never sees. Two more products are held
out: `python -m loadpath.evals.heldout.oneshot`, never tuned on.

## The score

Eleven questions, each answered by the grader that answers it: the picture from the same camera (`reference`), the lines inside the picture that
the result lacks (`picturedetail`, drawn red in `missing-lines.png`), the surface
(`classa`), the openings, every part placed, every part held (`retention`), clean edges round
every opening and snap pocket (`rimcheck`), the halves joined and possible to put together, strength,
the interior (`loadpath interior`), and whether the process can make each half (`processcheck`). A product is finished only with all eleven.
`corrections` counts what a person changed after the first try.

## What a picture does not hold

- **Size.** One known length has to be given.
- **Thickness.** A taller body on a fuller lower rim draws nearly the same outline from above. Matching the picture to 1 mm says little
  about it: see the table. Give the height, and the width, when they are known: a spec sheet has all three.
- **The far side.** It is assumed to mirror the near one, and the underside to be like the top. A port there is listed as `unseen`. Described
  (face, size, place) it is cut as told, and the score says how many were told; only named, it fails the row.
- **Where an opening is, closely.** A corner marked to a pixel or two puts it within about a millimetre. A part that looks out of two openings
  knows the distance between them, so the second moves onto the part.

- **Grooves and other small relief.** The form is one smooth block or turned body. A line round the product can be marked (`seam`): the halves
  part there, in a groove as wide as the picture shows. Its depth is assumed equal to its width. Other relief is not drawn. `exterior.step` is
  the smooth body; grooves and openings are in `exterior.stl` and the halves.
- **Whether a hole goes through.** Small holes and slots are read from the picture (`picturedetail.holes`) and all are cut through the skin, so a
  screw's recess becomes a hole. Read 2026-12-31: the room sensor's slats 2.0 to 2.5 mm wide (maker's 2.0) and 0.3 to 0.8 short (since 2027-01-02, 0.1 long: the lit wall at a hole's far side is read too), the Ubo's
  1.5 mm speaker holes 1.5 x 2.1 on a face seen at a slant.

- **A port's true outline.** Renders often block a port in as a rectangle. Where a known connector (USB-C) shows in an opening, the opening is drawn
  round that connector's shell with one gap all round, whatever the picture has, and the report says so (`follows`).
- **A window is its glass.** An opening a part stands in (a watch's glass, a button) takes that part's own outline and the fit's gap when the
  picture's reading is too small for the part or no bigger than it can tell (3 sigma a side).
- **What gives when a part does not fit.** The outside is known exactly only where a size was given. The opening a part stands out of takes its outline
  too, and the body's corners get sharper by what a board is short there, within three sigmas of the picture's reading. More than that is refused.
  A groove's depth no picture shows, so it is what the parts behind it leave, at most its width.
- **How the halves are held.** Snaps come first. Where none fits, screws go in from the underside, which no picture of the product shows. A brief
  that names `split.screws`, or sets it to false, is left alone.

## Outside, 2026-12-31

Camera and light unknown, sizes in mm. "Median off" is the distance between the skin the picture shows and the maker's, p95 the
distance 95% of it is within.

| Product | True | Read, length given | Median off (p95), all three sizes given |
|---|---|---|---|
| tinywatch | 48.9 x 37.4 x 12.5 | 48.9 x 39.0 x 16.5 | 0.01 (0.31) |
| multisensor | 62.2 x 55.0 x 40.4 | 62.2 x 51.6 x 35.1 | 0.01 (0.20) |
| omi | 25.5 x 25.5 x 11.9 | 25.5 x 25.5 x 11.2 | 0.02 (0.16) |
| ubo | 130.1 x 99.2 x 51.2 | 130.0 x 98.0 x 56.4 | 0.01 (0.91) |

The last column is of 2026-12-31 with corners, rims and chamfers read side by side; before that it was 0.14 (0.63), 0.01 (1.27),
0.02 (0.17) and 0.02 (2.15). The middle column is older. A large p95 is a shape the form cannot draw: the Ubo's front slants.

## Whole products

| Date | Product | Rows passed | What is wrong with it |
|---|---|---|---|
| 2026-12-31 | sensor puck, our own render, view given | 4 of 8 | Joint across the top face, back half nearly solid, front half at 0.53 of its drop load, cannot be put together |
| 2026-12-31 | the same, main 620a758f | 3 of 8 | Joint round the side and a real tray for the base; the cover's study is refused, so there is no cover |
| 2026-12-31 | omi, all three sizes given, main 62a83a55, 28 min | 5 of 9 | First whole one. Nothing locks the lid on; the cell leans on the board's chips; the board has no play in its seat; ragged ends on some ribs; the groove round the maker's pendant is not there (the `detail` row, added since, fails it) |
| 2026-12-31 | sensor puck, same render, main 449cc980, 41 min | 5 of 9 | It closes, on six snaps. Ribs do not hold the base (1.31 of 1.5), so the general optimizer drew it: a nearly solid rim, 1.10 of 1.5, a 0.48 mm sliver. The motor can slide 4.5 mm down onto the board |
| 2026-12-31 | sensor puck, redrawn with a real USB-C, main 20abc182, 27 min on GitHub | 8 of 11 | Rounded port, four clean snap pockets, ribs hold the base (1.99 of 1.5; cover 3.45). The battery can slide 1.8 mm up to the board, the socket's faces leave the board no play across, 0.48 mm of wall beside the port |
| 2026-12-31 | room sensor, main 20abc182, 146 min on GitHub | 7 of 11 | Every part placed and held, outside within 0.2 mm where seen. Nothing locks the halves; ribs did not hold the cover's port (1.19 of 1.5), so the general optimizer drew it, lumpy, in two hours |
| 2026-12-31 | omi, main 6853b2cf, 28 min | 7 of 11 | Three of four magnets had a place, and not the charger's; nothing locks the halves; the cell is loose. Since then the magnets keep the charger's pattern and all nine parts are placed |
| 2026-12-31 | omi, main 7266347c, 23 min | 10 of 11 | All nine parts placed and held, two snaps, 6.83 of 1.5 on the weaker half, clean openings. Interior 59 of 65: the parts fill the height to 0.04 mm where printed nylon needs 0.36, the halves have 0.11 mm of room where they meet, 24% of the upper half's inner wall is uneven, one narrow slot, one toothed edge |
| 2027-01-01 | sensor puck, main 9ec09a52, 24 min on GitHub | 10 of 11 | Every part held, four snaps, 1.76 of 1.5 on the weaker half, clean openings. Interior 65 of 67: a groove 0.1 mm deep beside the lip, since fixed |
| 2027-01-01 | room sensor, main 9ec09a52, 85 min on GitHub | 6 of 11 | Every part placed, halves join. Ribs hold the cover to 1.47 of 1.5 at a snap, so the general optimizer was asked, and stopped on a load that touches nothing |
| 2027-01-01 | watch, main 9ec09a52, 54 min on GitHub | 5 of 11 | The battery has no place: 0.46 mm too little height between display, board and back |
| 2027-01-01 | sensor puck, main 4215b206, 29 min on GitHub | 11 of 11, and wrong | The groove by the lip is gone; interior 68 of 68, 1.76 of 1.5 on the weaker half. Seen close up, four of the lip's eight ends have a notch at the foot, which `edges` did not read and now does (10 of 11), and the base's two long ribs change height in steps and swoops |
| 2027-01-01 | pendant, main 4215b206, 19 min on GitHub | 10 of 11 | Interior 63 of 67: the board has 0.04 mm of play along its height, a quarter of the base's inner wall is lumpy, one slot would hold powder, one edge in saw teeth for 7 mm |
| 2027-01-01 | the two held-out products, main a501d95e, run once | 3 and 2 of 11 | Not designed: in each, one part of six finds no place in the outside that was read. The outsides are right to 0.05 and 0.31 mm (median) where the picture shows them; the second also misses one of its four openings |
| 2027-01-01 | sensor puck, main be72489f, 20 min | 10 of 11 | All eight lip ends whole, 10.4 g base at 1.75 of 1.5. Interior 68 of 69: one edge in saw teeth for 5 mm. By eye, the long ribs' tops sag between their supports |
| 2027-01-02 | watch, main 1e31aa3f, stopped by hand after 50 min | not scored | Every part placed, the cell too; four lip snaps hold the halves at 1.5 of 1.5. The board has no stop of its own on three sides and leans on a side button in a drop, so the front reads 0.75 of 1.5 whatever its ribs (#287) |
| 2027-01-02 | room sensor, main 875ebf4b, run locally | 6 of 11 | All four parts placed, 8 of 8 openings clean. The base reads 1.09 of 1.5 at the board's stops between the vent slots (#290); the cover 1.49 at a snap bar sized 3% weak, since fixed (51addbe8) |
| 2027-01-02 | pendant, main 875ebf4b, on GitHub | 10 of 11 | 6.68 and 4.10 of 1.5. Interior 87 of 89: a 0.05 mm ridge round the charging contact reads as a lumpy wall, and one slot 0.16 mm wide would hold powder |
| 2027-01-02 | watch, main 875ebf4b, 44 min | 6 of 11 | First whole one, outside 90% on the picture's edges, five clean openings. Two buttons slide 0.8 mm, the board stands on some twenty thin posts, and the back holds 1.1 of 1.5 at them |
| 2027-01-02 | sensor puck, main 2d1cd421, on GitHub | 11 of 11, and wrong | 2.21 and 3.39 of 1.5, 15 of 15 edges clean, ribs level. The run itself read 10: the widths of its solder pads were lost before the wiring check, and with that fixed (cd32c476) the same parts read 89 of 89 inside (the wiring row if the pads are 1.5 and 2.0 mm wide, which we assumed). Looked at from four sides and at every snap. One corner of the port is 0.008 mm off the surface. Not printed. **Its cover's four hooks hang from square corners, where printed hooks break, and nothing read that until 706da1f9: with that row it fails** |
| 2027-01-02 | pendant, main e9eeed54, on GitHub | 10 of 11 | 6.53 and 3.91 of 1.5; 90 of 91 inside (a 0.16 mm slot between two holders). Seen close up, its four magnets had no holder: they were carried by the contact they stand 1.5 mm off. With a holder each (c1bcc235, drawn here) the magnets are held five ways and glued the sixth, and holders of different parts crowd each other |
| 2027-01-02 | Ubo, main 2d1cd421, 62 min on GitHub | 5 of 11 | Out of memory is gone. One half designed; flakes of 0.0003 mm^3 its cuts left had it refused as eight bodies, so the other was never drawn. Fixed in c1bcc235 |
| 2027-01-02 | room sensor, main e9eeed54, on GitHub | 9 of 11 | Base 0.81 of 1.5: strong enough with ribs, but a plug pushed in moves its port further than allowed, so the general optimizer drew it, lumpy, and did worse. 77 of 84 inside; at its worst sizes the board catches on the base going in. Seen close up, the end slot and dot of its side vents (and so of the far side's) were stubs: the hand-drawn mark cut their rims. Since then holes are read whole and to their far rim (8.73 and 3.79 mm where the maker's are 8.6 and 3.66), and a wrong hole in a marked grille fails `detail` |
| 2027-01-02 | pendant, main 57b520ef, run locally in 10 min | 9 of 11 | 6.28 and 3.78 of 1.5; each magnet in its own ring. 109 of 111 inside: the motor's saddle runs out to a thin edge (which also fails `makeable`), and a post stands 0.16 mm from the lip |
| 2027-01-02 | puck, main 57b520ef, run locally in 22 min | 11 of 11 | 90 of 90 inside, 1.61 and 6.16 of 1.5. All four hooks cut open: 0.63 mm round roots. Every corner looked at close up; nothing found. The wiring rows assume solder pads 1.5 and 2.0 mm wide. Not printed |
| 2027-01-02 | pendant, main f97726aa, run locally | 10 of 11, then 11 | 6.26 and 3.80 of 1.5; 111 of 111 inside. The run itself failed `interior` only because `ribs` returned nothing for a part with no ribs; read again on 4389519e it passes. Not finished to the eye: small spurs at the ring ends and a wavy top on the motor's pad, which no row reads |
| 2027-01-02 | Ubo, main ce57433b, stopped at 200 min on GitHub | 5 of 11 | All three parts placed. Two catches stood behind its open front with no wall to hang from, so their pull touched nothing and the base went to the slow optimizer. Fixed in 83612dee |
| 2027-01-02 | puck, main 15d8508d, run locally in 23 min | 10 of 11 | 1.64 and 6.01 of 1.5; 91 of 92 inside. One stepped holder in each front corner where there were two ribs and a stop, and rounded post feet. New and right to fail: the low ribs in those corners curl up the wall (`sags`, six places) |
| 2027-01-02 | watch, on GitHub | 5 of 11 | The right button found no place: its hole was read 0.69 mm high, and the step that corrects a misread opening took the button's own word for it. Fixed in f06fe8eb |
| 2027-01-02 | watch, main f06fe8eb, run locally in 33 min | 9 of 11 | First time all seven parts are placed and held: 2.57 and 1.93 of 1.5, 103 of 105 inside. The plates that stop the buttons have straight corners across the holes' round ones (`edges`), a fifth of one half's inner wall is lumpy, and its socket sits 1.9 mm in, as the maker's does |
| 2027-01-02 | room sensor, GitHub, main 4389519e, 125 min | 10 of 11 | 1.80 and 1.49 of 1.5 (the library passes a part within 2 %). 76 of 83 inside, most of it from one half: ribs were strong enough, but a plug pushed sideways moves what it holds 1.17 times as far as it may, so the general optimizer drew it lumpy. Close up: two vent slots at the far end of a side had come out as one square hole, which no row caught (their rims touched in the picture; read apart since) |
| 2027-01-02 | Ubo, main 95c3679f, 60 min on GitHub | 5 of 11 | Its front frame is clean, 12 of 1.5 on tetrahedra, three snaps on solid wall. The back's ribs were sized, then the step that draws and checks them ran out of 14 GB |

The rows before `8 of 11` were scored out of nine, before `detail` and `edges`. The puck of those rows had a square port and a box for a socket, our own
drawing's fault; `edges` fails all six of its snap pockets and the port. It has since been redrawn with a real USB-C receptacle.
