# What went wrong where, line by line

**If you work on the library, do not read this file.** It names the lines and openings these held-out products failed on, and reading it is tuning on them. The scores
and the kinds of failure are in [../README.md](../README.md), "Parts lists".

## The run

2026-12-31, main af248d68, four cores shared with other work. `python -m loadpath.evals.heldout.bom OUT --plan`.

| what | when |
|---|---|
| key, forms, lists and the answering rule fixed | commit 86f87d25, before anything of loadpath had read a list or a form (the rule had been tried on two of the library's own products, the room multisensor and the Ubo Pod) |
| first run, five products | on that commit |
| changed after it | `puck` ended in an error, so `puck-b` was added beside it: the same board, saved by its maker for the released KiCad 10. The answering rule was put right in two places: it had told the program that the keyboard's board shows in its speaker grilles, and that two of its jacks have no opening. `facts.mouths` names connectors as the board file does. No role, opening or size of the key changed |
| second run | every score of the five was the same as in the first |

### From the form and the list alone

| product | lines | parts | worst size error, mm | mouths | questions (stop / help) | assumed | unsaid | sound brief | planned |
|---|---|---|---|---|---|---|---|---|---|
| watch | 5 of 6 | 2 of 2 | 2.2 | 1 of 6 | 2 / 3 | 10 | 0 | no | no brief |
| keys | 43 of 45 | 1 of 5 | 18.09 | 1 of 38 | 20 / 5 | 6 | 0 | no | no brief |
| token | 14 of 27 | 1 of 1 | - | 0 of 4 | 17 / 0 | 5 | 0 | no | no brief |
| puck | error: TypeError: 'NoneType' object is not subscriptable | | | | | | | | |
| puck-b | 9 of 12 | 2 of 4 | 1.06 | 1 of 4 | 9 / 5 | 9 | 0 | no | no brief |
| pad | 26 of 29 | 3 of 6 | 0.0 | 0 of 12 | 13 / 1 | 22 | 0 | no | no brief |

### With each question answered

| product | lines | parts | worst size error, mm | mouths | questions (stop / help) | assumed | unsaid | sound brief | planned |
|---|---|---|---|---|---|---|---|---|---|
| watch | 5 of 6 | 2 of 2 | 2.2 | 6 of 6 | 2 / 3 | 12 | 0 | yes | below |
| keys | 43 of 45 | 3 of 5 | 18.09 | 13 of 38 | 20 / 5 | 17 | 0 | no | no brief |
| token | 14 of 27 | 1 of 1 | - | 4 of 4 | 17 / 0 | 20 | 0 | yes | below |
| puck | error: TypeError: 'NoneType' object is not subscriptable | | | | | | | | |
| puck-b | 9 of 12 | 3 of 4 | 1.06 | 3 of 4 | 9 / 5 | 17 | 0 | yes | below |
| pad | 26 of 29 | 4 of 6 | 0.0 | 4 of 12 | 13 / 1 | 35 | 0 | yes | below |

Each case takes 1 to 11 s and 0.1 to 0.4 GB. The forms take 28 s (watch, 0.8 GB), 47 s (keys, 1.7 GB) and a second each for the others.

## Lines sorted wrong (22 of 119, the puck counted as `puck-b`)

| product | line | sorted as | is |
|---|---|---|---|
| watch | Printed case parts | unknown | printed |
| keys | J8, S2B-PH-SM4-TB_LF__SN_ | on-board, which is right, but the name comes out as `..._LFSN_`, so the scorer cannot find the line | on-board |
| keys | SP1, Speaker Pads | place | on-board |
| token | the 13 resistor and capacitor rows (`100n, C_0402, 402, "C7, C9, ..."`) | unknown, and asked about one by one | on-board |
| puck-b | GDEY0154D67 e-paper panel | printed | place |
| puck-b | Cable JST ZHR-5 to ZHR-5 | on-board | cable |
| puck-b | Stick-on feet | place | consumable |
| pad | Kailh switches, tactile buttons, alternative tactile buttons | place | on-board (all three are soldered to the main board) |

## Parts with no body (of 18)

Alone 9: keys: cell, speakers, touch pin, antenna; puck-b: display, dust sensor; pad: display, encoder board, motor. Answered 5: the touch pin, the antenna, the encoder board and the
pad's display have no size we could read, and puck-b's display is taken for a printed part and never asked about.

Sizes: watch's board is 2.2 mm too high (no model for some parts: 3 mm assumed each) and its cell 1 mm longer than the code (the maker's CAD has it bare). keys' board is 18.1 mm short because its four plugs
stand out of the board's edge and the file has no model of them, and 3.3 mm low for want of the XIAO's. puck-b's board: 1.06 mm.

## Openings (64)

| | alone | answered |
|---|---|---|
| right | 3 (watch port, keys port, puck-b port) | 30 |
| not read one by one | 29 | 29, less key-15, which has the middle of its group |
| read, and nothing or the wrong part given | 32 | 6: keys touch and both grilles, puck-b window, pad window |

- Read as one group ("one of 12 holes of one size"): the 12 natural keys, the 7 sharps, the 4 plugs, the pad's 6 keys. `key-15` counts as right only because it is the group's middle one. Told what shows
  there, the program gives the keyboard's groups to its board; the pad's group holds the display's window too, so no one answer is true of it.
- The two speaker grilles come out as two groups that each take holes from both ends (32 and 14 holes, by size), 117 and 124 mm wide.
- Not read at all: the pad's motor bore, a 36 mm hole in the floor of a 60 mm recess 1 mm deep.
- Read, nothing given, alone: 13 holes over switches that are in the board's own file (watch 4, keys 2 levers, 2 arrows and key-15, token 2, pad 2); 4 display windows; 6 connectors or cards (3 jacks, the token's
  USB and the pad's USB and card, whose boards come out with no connector read at all); 4 lights; 1 slide switch; 1 touch pad; 2 grilles; 1 air opening.
- puck-b's 8 side slots are read, 9 to 42 degrees off the side each is asked about on. They count nowhere: they show air.

## What stops a brief

- `puck`: `TypeError: 'NoneType' object is not subscriptable`, kicad.py line 734. The file is from KiCad 10.99, whose footprints have a `(transform (translate ...) (rotate ...))` block and no `(at ...)`.
- `keys`: `board.fit`, "it is 130.2 x 37.0 x 7.6 mm and the form is 130.0 x 43.7 x 20.9 mm outside": its jacks end flush with the outside on both sides. And `board.ports`: no way of turning the
  board brings all its ports to their openings.

## Planned with `loadpath enclosure` (no `--run`)

One at a time, under the crew's lock. No product has every part placed.

| product | time, peak memory | what it says |
|---|---|---|
| watch | 288 s, 5.4 GB | stops: "group board could not be placed": 2.00 mm short of its 0.25 mm clearance, the USB-C 0.24 mm. The board is read 2.2 mm too high |
| token | 75 s, 1.3 GB | board not placed: 0.65 mm short |
| puck-b | 157 s, 2.2 GB | stops: "group board could not be placed": 7.63 mm short. The maker's board has 0.8 mm of air to the wall all round |
| pad | 1811 s, 12.2 GB | controller board and the four magnets placed; the main board 7.14 mm short, the motor 0.65 mm. The maker's housing has a bore for the motor, which the form's reader did not find |

keys has no sound brief, so nothing was planned; puck has no brief.
