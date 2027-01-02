# The fit and assembly standard

What a pass has to mean: **the real parts, at the worst sizes their process and their datasheets allow, go together in
some working order, stay together, and line up.** That holds for an enclosure round its electronics and for a mechanical
assembly alike. This page says what is promised, which check answers for it, what each check cannot see, and how often the checks are wrong.
It is the target; [What is true today](#what-is-true-today) says how far off it is.

The checks are the ones in [INTERIOR.md](INTERIOR.md) (`python -m loadpath interior PRODUCT`) and
[TOLERANCES.md](TOLERANCES.md). There is no second set.

## Six questions, asked of every part

| question | a pass guarantees | read by |
|---|---|---|
| `in`: does it go in? | in one working order for the whole product, every part has a path from outside to its seat that touches nothing, as a rigid body; only a declared snap or a soft part may bend, by no more than its material allows | `assembly` |
| `seats`: does it reach its place? | nothing keeps it off its seat or runs into it: no shared volume with any other part, bought or made | `clearance` |
| `held`: does it stay? | something stops each of the six slides and six turns, within the play the seat is drawn with; whatever is said to hold it (screw, snap, glue) is there in the geometry and engages | `holding`, `assembly` |
| `linesUp`: does it meet its opening or mate? | port, button, light or shaft sits in its opening with the play, the tilt and every tolerance between them used up in the bad direction | `openings`, `interiorfits` |
| `room`: can a hand, a tool and a cable reach it? | the plug that mates with it, the cable's bend, and the driver of each screw have a clear path while they are needed | `openings` (plug from outside), `wiring` |
| `closes`: does the product shut and stay shut? | the halves meet with every part inside, their lips enter, each snap reaches its undercut without passing its strain, each screw finds its thread | `seams`, `assembly`, `interiorfits` |

**Worst case.** Each question is answered at the limits: bought parts at the end of their datasheet or class tolerance
that hurts, made faces out by the accuracy of their process and closed by its bias (`interiorfits.TOLERANCES`,
`dfm_reference.MATERIALS`, `fits.HOLES`). A chain of three or more independent dimensions may be read as a root sum square when the
row says so and gives the share that will not fit. A row read only as drawn is not a pass of the question; it says `"case": "drawn"`.

**Undecided is not a pass.** A check that cannot tell (no path found within its search, a screw with no position given, an accuracy nobody
published) answers `unmeasured` and names what it needs. One undecided question means the product does not pass. "No path found" is
written as that, never as "cannot be assembled": the searches are finite.

**A declaration is a claim to check.** `held: "snap"` says a snap is meant to be there. It is a pass when the hook and its undercut are found and
overlap, a fail when they are not, and undecided when the geometry cannot show it (glue, a magnet).

## The report

`interior.json` gains one block. Rows keep the names of [INTERIOR.md](INTERIOR.md#the-report); a row that answers one of the six
questions says so with `fit` (the question), `part` and `case` (`worst` or `drawn`).

```json
"fit": {"verdict": "undecided",
        "parts": {"board": {"in": "pass", "seats": "pass", "held": "fail", "linesUp": "n/a", "room": "undecided", "closes": "n/a"}},
        "needs": ["board: room: the plug of J2 (give `mates` with its size)"]}
```

An answer is `pass`, `marginal` (known, and some of the products made will not fit: a row that warns, with the `share` where it can be given),
`undecided` or `fail`. `verdict` is `fail` if any answer is, else `undecided`, else `marginal`, else `pass`. A question read only as drawn or as
declared is `undecided` until a check reads it at its worst. The score's own `ok`
needs a `verdict` of `pass` or `marginal`, so a product with an undecided fit is not ok, and the summary says what is not decided. `n/a` is only for a question that cannot apply (a battery has no
opening) and its row says why.

New optional fields of the product file, so that a fit can be asked about. All are mm in the closed product's frame:

```json
{"parts": [{"id": "lid", "held": {"by": "screw", "screws": [{"size": "M2.5", "head": [4, 4, 21], "toward": "-z", "length": 8}]}},
           {"id": "door", "held": {"by": "snap", "hooks": [{"at": [0, 10, 5], "toward": "+x", "undercut": 0.6, "length": 7, "thickness": 1.2}]}}],
 "components": [{"id": "J2", "installedOn": "board", "mates": {"toward": "+x", "size": [9, 6, 4.5], "cable": 3}}],
 "fits": [{"inner": "shaft", "outer": "bearing", "class": "H7/g6"}],
 "moves": [{"part": "arm", "about": "+z", "at": [0, 0, 0], "range": [-90, 90]}]}
```

A screw may also say `headShape` (`socket`, `button`, `pan`, `countersunk` for ISO 7046 and 2009, `countersunk socket` for ISO 10642) and `nut` (`true` for a loose
ISO 4032 nut of its size, or `{"flats": mm, "height": mm}`); the rest is in [INTERIOR.md](INTERIOR.md).

For mechanisms (`python -m loadpath.mechfit PRODUCT.json`): `kind` (`bearing`, `screw`), `tolerance`, `ground` and `endPlay` on a part, `play` in place of `class`, `with` for
the parts a joint carries, `ask` for the questions the file can answer, and `process: {"type": "fdm", "holeBias": -0.13, "holeTolerance": 0.03}` for a printer whose test hole was measured.

## What each check cannot see

| check | blind to |
|---|---|
| `assembly` | a way in it does not find: three slides and a pull, tilts to 45 degrees about 25 pivots, or turning while sliding on a 0.4 mm grid (it then says `unmeasured`, and names the nearest way and what stops it); a corner that overlaps by the same small amount along both axes; what stands closer than 0.2 mm together along the way; soft parts and cables; whether hands can hold the part on that path |
| `assembly`, screws ([fastened.py](../loadpath/fastened.py)) | whether they are enough for a load (only whether the farthest edge takes a pull of 90 N), and how far an edge bends before it breaks; slots and holes under 200 degrees round; an undercut or raised countersunk head; a loose nut that is not a hexagon in a pocket, and whether the part is strong enough round one; a size other than M1 to M10 unless `size` says it (M12 to M20, `#4-40`, `1/4-20`), and then heads and nuts its table leaves out. Where no size is given it asks whether *some* metric screw works |
| `clearance`, made parts ([madeclearance.py](../loadpath/madeclearance.py)) | a part turned in its seat; a slanted face, whose room is read along the axis and so up to 1.4 times too wide; four parts that stop one another in a ring; a screw's own hole as drawn (ISO 273's middle series is taken); how far a soft part squeezes |
| `holding` | friction and glue; a hold that only exists while the cover is on is not told apart from one that is there during assembly |
| `openings` | tolerances past a root sum square of two; an opening the brief never mentions; the board's tilt in its seat |
| `seams`, closing ([closing.py](../loadpath/closing.py)) | parts turned or tilted as they close, so a square-edged hook too stiff to bend aside is undecided; a snap that catches over 5 mm wide or 5 mm away; the push on a hook that turns as it bends, or strained far on a card with no strain at yield (it reads high); a hook held bent by what touches it away from its tooth; friction measured on a printed face; whether a soft part squeezes in. A soft part drawn into another, and a hook it cannot tell, are `unmeasured` |
| `wiring`, plugs and ways ([plugroom.py](../loadpath/plugroom.py)) | the hand behind the fingers, plugs that go on at a slant; a lead within two grid cells of its passage (0.4 to 0.8 mm) is undecided unless it is seen to lie there |
| `wiring`, leads at their own lengths ([leadset.py](../loadpath/leadset.py)) | a lead with no `length`; one bent to shape before it goes in; spare length of a flat cable anywhere but along its shortest way; the order a hand tucks them in, sleeves and ties; a last part that turns or slides home in two moves; the pull of a lead laid another way than it was found lying; what a JST plug or a crimp outside AWG 22 to 32 holds (no source) |
| `interiorfits` | the play of the lip between halves, a screw's clearance hole, tilt |
| `mechfit` (shafts, bearings, screws and joints with no enclosure round them) | threads as threads (a screw is a cylinder); ways in that turn or tilt; two joints moving at once; whether anything stops a turn; a catch narrower than its 0.1 mm grid; a printed press, until a test hole says what the printer does |
| all | fingers, creep, warping |

## How reliable the checks are

Two counts, from a set that is part of the repository and runs in CI:

- **Missed faults.** Good assemblies with one known fault put in, wrong by construction: a part 0.3 mm over its gap, a path
  closed, a stop taken away, a port moved, a hook that reaches nothing. A fault counts as caught only when a row about *that part and that question*
  fails; undecided is counted apart; any other result is a miss. The size of the smallest fault caught is reported too.
- **False alarms.** Products people build and ship, from their makers' own CAD (`loadpath/evals/interiors`), and the good assemblies before
  the fault went in. Every failing answer is looked at: either the check is wrong and is mended, or the reason it stands is written down.

The target is no missed fault, no unexplained false alarm, and fewer undecided answers each time. A limit never moves to get there.
Some faults are kept back from whoever mends the checks, so that a check is not fitted to the examples.

## What is true today

`python -m loadpath.evals.fits` puts 50 faults into four good assemblies, one at a time: a board in a screwed box (PA12 by SLS) and a cell in a
snapped one (PETG by FDM), a board wired to a cell, and a printed bracket in the screwed box, every gap drawn. 2026-12-31, with the fastenings of [#241](https://github.com/connorwhite-online/loadpath/issues/241),
the closing of [#242](https://github.com/connorwhite-online/loadpath/issues/242) and the plugs and leads of [#244](https://github.com/connorwhite-online/loadpath/issues/244) in (before any piece of [#239](https://github.com/connorwhite-online/loadpath/issues/239): 13 of 25 caught, 12 undecided):

| question | faults | caught | marginal | undecided | missed |
|---|---|---|---|---|---|
| `in` | 6 | 4 | 1 | 1 | 0 |
| `seats` | 13 | 11 | 2 | 0 | 0 |
| `held` | 2 | 2 | 0 | 0 | 0 |
| `linesUp` | 4 | 4 | 0 | 0 | 0 |
| `room` | 12 | 12 | 0 | 0 | 0 |
| `closes` | 13 | 13 | 0 | 0 | 0 |
| all | 50 | 46 | 3 | 1 | 0 |

None is missed only because the `fit` block now says `undecided` where a question was read as drawn or as declared. Its first count was 11 of 17 caught, 6 passed.

**Made parts against each other** ([#257](https://github.com/connorwhite-online/loadpath/issues/257), [evals/fits/made.py](../loadpath/evals/fits/made.py), tests/test_madeclearance.py, 2027-01-01). Nine faults in a PA12
bracket in the PA12 box: `seats` was not asked of a made part, so none of its eight had an answer; five overlaps and a tight pocket already failed under `closes`, and three passed everywhere. Now:

| fault | before, any question | now |
|---|---|---|
| bracket 0.1 and 0.3 over its pocket; a rib of the lid, and the bracket's arm, through a boss; the lid's post 0.3 into the bracket | `closes` fails | `seats` and `closes` fail, with the volume shared |
| 0.5 mm short of room in its pocket | `closes` fails | the same |
| 0.05 mm between a wall of the shell and a rib of the lid | passed | `seats` fails: 28% too tight, with the screws' 0.2 mm of play used |
| the lid's post drawn on the bracket, no room | passed | marginal: the screws draw it shut, 81% do not close flush |
| a rib of the lid 0.05 from a boss | passed | marginal: 8% too tight |

No false alarm on the three sound brackets, nor in `seats` on five makers' products (the Ubo Pod was not read). The room between two halves across their way in stays one row of `closes`, not counted twice. It adds 0.1 s on TinyWATCH and 0.1 to 5 s on the other four, one thread.

**Ways in** are read at the worst sizes since [#240](https://github.com/connorwhite-online/loadpath/issues/240). A way 0.1 to 1 mm narrower than they take never passes
(tests/test_waysin.py): it warns, fails, or, where the part overlaps as drawn, is undecided and says by how much and where. It fails as shut in only where
that is proved, by the widest flat disc the part holds against every opening, or by going through every pose it can reach. The fault undecided above, a ledge 0.1 mm smaller than its
board all round, is finer than the 0.11 mm that last search allows for. No maker's product fails. TinyWATCH's board (0.26 mm into its case at the USB socket on a straight pull) and the Ubo Pod's Pi are
undecided, and TinyWATCH's back warns. The reading takes about a second on Omi, the multisensor and the NearDAP, 45 s on TinyWATCH and about 7 minutes on the Ubo Pod.

**Fastenings** ([#258](https://github.com/connorwhite-online/loadpath/issues/258), tests/test_fastened.py, 2026-12-31), sound ones and faults wrong by construction, before and after:

| kind | faults caught | sound ones failed |
|---|---|---|
| a loose M3 nut in its pocket, drawn as a part: turns, does not go in, open toward the head, shut in, too low | 0 to 6 of 6 | 0 to 0 of 2 |
| the same nut not drawn | 6 to 6 of 6 (before, every loose nut failed) | 2 to 0 of 2 |
| a countersunk head: no countersink, too narrow, 118 or 60 degrees, a lid thinner than the head, a flat head on a cone | 0 to 7 of 7 | 3 to 0 of 3 (the driver's way) |
| screws in one line, a diagonal, the middle or a corner of a 2 mm lid | 0 to 4 of 4 | 0 to 0 of 3 |
| one diameter of thread in a soft rubber | 0 to 1 of 1 | 0 to 0 of 2 |
| `#4-40`, `10-32`, `1/4-20`, M12, M20: too tight, too loose | 4 to 10 of 10 | 5 to 0 of 5 |

Nobody else has put faults to these, and no part was printed. On the makers' products no verdict on a fastening changed; the new row for the edges fails none and warns on two: TinyWATCH's back
breaks at 58 N and the Ubo Pod's cover at 77 N of the 90 asked, by first yield at a far corner, which nobody has measured.

**Shafts, bearings and joints** ([mechfit.py](../loadpath/mechfit.py), `python -m loadpath.evals.fits --mechanisms`, 2026-12-31; `loadpath interior` reads a product with `fits` or `moves` this way): seven faults in two published
mechanisms, all caught, no false alarm on the sound versions. Open BVM's planetary gearbox (24 parts): a shaft 0.05 mm over its bearing's bore, a loose
bearing with nothing under it, a screw 4 mm too long (2 mm still clears there), a bearing left till its carrier is on, a hex bar nothing stops. SO-ARM101 (22 bodies): a post and a
peg met only part of the way round. More faults are in tests/test_mechfit.py on a mechanism made for it, among them a shoulder that slips through its bearing, a screw that never reaches its thread and an arm that touches in the last 19 degrees of its turn.

As their makers publish them, both fail, and each reading was checked by the volume the two solids share. The gearbox's file has the hex bar 485 mm3 into the second gear
module, whose middle is a copy of the first one's D-shaped bore, and the round motor shaft 4 mm3 into the first: the sound version mends both and opens the motor's pilot by 0.4 mm. It is
still `undecided`: its clamping screws are not in the file, and M8 in 12.6 mm of plastic is under the 15.7 mm that holds the screw's full strength. SO-ARM101, turned through its URDF's limits one joint
at a time from the drawn pose, meets a neighbour near the end of five joints (the last 1 to 5 degrees of shoulder and lift, 7 of the elbow, 10 of the gripper, a 0.3 mm graze
at -115 degrees of wrist roll) and comes within 0.2 mm on the sixth; in the drawn pose its servos stand up to 0.2 mm into their pockets. The limits in the file are wider than the parts.

False alarms: none on the good assemblies. On three makers' products (79 answers; 28 were undecided at the first count, 4 are now) four answers fail, for three reasons, and all stand:

| product | answers | fail | undecided |
|---|---|---|---|
| room multisensor | 15 | 1: its USB-C socket sits 1.3 mm behind the wall | 3 |
| TinyWATCH S3 | 28 | 3: its USB-C socket sits 1.9 mm behind the wall; its back has 0.20 mm of room in all, which counts for both halves | 1 |
| Omi | 36 | 0 | 0 |

A thin USB-C plug works in both openings, the largest one USB-IF allows does not. The back is explained under closing, below. Nobody has measured a
built one of these three against the reading, so "stands" means the drawing cannot meet the limit, not that a user has seen it fail.

A second set of 11 faults in another assembly (a PETG box by FDM) is kept out of the repo, and the checks' authors have not seen it: 11 caught, 0 undecided, 0 passed
(2026-12-31, at 9eb034bb; 10 and 1 before the shut-in proof). It is there to show that the checks do not only know the faults they were written against.

Screws on makers' products, found from the holes alone: TinyWATCH's 2, Omi's 3, the multisensor speaker's 4 and Ubo's cover's 4. All are marginal,
none fails: their holes are drawn close to the screw, and printing closes them. One screw answer fails and stands: the Pi 3 case's file puts the Pi 0.45 mm to
the side of its four posts, to centre it in the socket holes, and an M2.5 has 0.13 mm to give in the Pi's holes. Both cannot be true of one built case.

Leads at their own lengths ([leadset.py](../loadpath/leadset.py), 2027-01-01, simulated): four of the `room` faults, two leads through a notch for one, a lead
clipped under the lid's tongue, one 2 mm shorter than its ends are apart, and a stiff one on a 2 mm pad. On three makers' products and loadpath's own band pod, none fails. The
multisensor's 40 mm sensor cable and the band pod's motor leads have a place; Omi's three leads (0.1 to 0.2 mm too thick at the worst sizes), TinyWATCH's cell lead and flat
and the band pod's cell leads are undecided. It adds 4 to 24 s of one core a product.

`room` asked of leads those makers fit (sizes assumed): all pass on Omi (3), TinyWATCH (2) and the multisensor (1). TinyWATCH's display flat was undecided
until 2027-01-01: its `exterior` draws the window as a pocket, so the flat behind the display began outside. A lead with less than a 0.2 mm cell to spare is now
settled on the surfaces themselves (`passage.py`), and a fail says how wide a lead could be.

Sockets on products people can buy (`python -m loadpath.evals.interiors.plugs --faults`, 2027-01-01, calculated, nobody has tried a plug):

| family | product | read | what it means |
|---|---|---|---|
| Qwiic (JST SH, 4 ways) | Ubo Pod, the socket inside | passes; only tweezers fit beside the plug | the maker's own use |
| | Ubo Pod, the socket outside | fails at the worst sizes | the hole is 7.0 mm wide, as is the plug with its flange (SHR-04V-S-B): drawn to the line, nothing left for tolerance |
| | RTK Postcard, both | fail as drawn | the windows are the socket's own outline, 6.0 mm wide: a 7.0 mm flange does not pass, and the plug without one (5.0 x 2.8) touches all round |
| 0.5 mm flat cable | Ubo Pod, the card reader's socket (Hirose FH19C) | goes in, bends away at 3 mm; the lever is undecided | no finger reaches it with the side board on the Pi, a small one does with it off; the maker gives no length for the cable |
| | TinyWATCH, the display's flat | passes | its lead only: how it is plugged is not read |
| U.FL | RTK Postcard, its optional aerial | fits, goes on, and its cable (4.5 mm bend) has one of four ways out; the tool is undecided | the housing's roof stops the 5 mm tool, so it goes on before the board goes in |

One fault put in by hand for each (a rib before the Qwiic plug, a part over the flat's lever, a wall 1.2 mm from its mouth, a roof on the U.FL) is caught. A rib of the case over the lever
is undecided, since the board can come off the stack. No product
sold with a U.FL plugged in was found with open CAD of both housing and board, so U.FL stands on an option its maker describes. The lever's 2.8 mm is the FH12's.

Closing on products people build. The snaps of the multisensor, Near-DAP, Omi and loadpath's own two split shells are all found, 2 to 5 catches 0.36 to
0.83 mm deep, and none fails. Two parts fail along one way across and stand, at the +-0.3 mm we have to assume for desktop FDM: the Pi 3 case's
plate has 0.48 mm of room in its hood, and 17% of pairs jam (3% on a printer that holds +-0.15); TinyWATCH's back has 0.20 mm between the case's walls,
about what a printed gap closes by, so half need easing on either printer. Ubo's light ring has no catch at all; its maker does not say how it is held, so it is no longer declared a snap.

**Round hook roots** (`loadpath/snaproot.py`, tests/test_snaproot.py, 2027-01-02). A puck's cover hung its four hooks from square corners, where printed hooks break, and passed: the strain `bends` reads is smoothed over the arm's thickness. Now the largest disc that rolls through the corner is read off the solid, and the row `hook roots` fails a hook whose strain times its notch factor (Peterson's stepped bar, 0.9072 (r/t)^-1/3) is past the allowance. `split.snaps.rootRadius` (default 0.6 of the thickness, no more than the undercut) draws it, and the hook is made longer for what is left. Read on makers' parts: a dev board case's lid (printed and in use) has square roots and fails; a room sensor and a watch have none to read. No hook was broken to check it.

**The push to close, and a hook left bent** ([#256](https://github.com/connorwhite-online/loadpath/issues/256), tests/test_closingforce.py, 2027-01-01). Nothing read either before. The push is the
makers' W = P (mu + tan a) / (1 - mu tan a) up the slope the two solids have, with Bayer's friction table and the arm's spring off its own mesh; it is held to EN 1005-3: 44 N for one arm at home,
and 200 N, standing, which about one adult in seven cannot give, as the most. Bayer's two worked examples (58.5 and 1346 N) come out within 1%, and the first drawn whole within 15%. A hook held bent may keep
20% of its strain at yield (Ticona, 3.5.4, a first-design limit), on a material whose creep was measured; no creep data is `unmeasured`. Twice the undercut, or twice the bend held, fails; 1.1 times does not.

| product | push on the stiffest hook, N, as drawn to worst | all at once | push | left bent |
|---|---|---|---|---|
| room multisensor (PETG, FDM) | 4 up; locks at friction 0.78 | 357 up | undecided | held 0.42 mm out at worst, 152% of what may be held: warn |
| Near-DAP (PETG, FDM) | 4 to 101 | 11 to 271 | warn | free |
| Omi (tough resin on aluminium) | 5 to bend it aside: its hooks have no slope to ride up | not read | warn | free |
| loadpath's shell with hooks (PA12, SLS) | 9 to 21 | 31 to 74 | pass | free |
| loadpath's shell with a lip (PA12, SLS) | 4 to 9 | 7 to 16 | pass | free |

None fails. "The stiffest hook" is one hook passed while the others are off theirs, the least it can take where the whole parts are solved (the multisensor's frame racks, so 4 N against 357 for all four): a pass there with a
warning on all at once means one end has to go on first. The wide spans are friction: the table has none for PLA, PETG or resin, so they get what any rigid plastic may have (0.20 to 0.78) and a worst case that only warns. `friction` in the
material narrows it. All of this is simulated; no push was measured on a printed hook.
