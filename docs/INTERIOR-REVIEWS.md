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
| `tinywatch` smartwatch | 37 x 49 x 12.5 | printed front and back, 8.1 g | 38% | 53 of 54 |
| `multisensor` room sensor | 55 x 62 x 40 | printed front and back, 35 g | 22% | 31 of 32 |
| `omi` pendant | 25 round, 12 | two milled cups and a resin frame | 45% | 60 of 62 |
| `ubo` Raspberry Pi computer | 99 x 130 x 51 | milled frame, printed cover and ring | | |
| `neardap` development board case | 31 x 48 x 12 | printed base and lid, four snap legs, 10.3 g | 45% | 36 of 38 |

The masses take PETG at 1.27 g/cm³. Sources, licences and every assumption are in each product's module.

## What the makers do that loadpath does not yet

- **One part does the holding.** The pendant's frame touches the cell all round, carries it on a ledge, and clamps the bare
  rim of the board. The outside is only a skin. ![pendant](images/interiors/pendant-maker.png)
- **They close with little.** A 1.5 mm hook and two M2 screws (watch), a snap groove (pendant), corner posts (room sensor).
- **One screw holds three things.** The watch's two screws go through the back into nuts soldered on the board, and the
  board's edge bears on a ledge in the front. So the board is the frame: no post, no boss, and no wall to find room in.
  ![watch](images/interiors/watch-maker-screws.png)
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

## 2026-12-31, ribbed walls (`loadpath/skinribs.py`, 66a0779c)

Same exteriors and components. Housing only; the scores are the checks of that hour, 1f0ba642.

| product | housing, and the maker's | score | better | still wrong, by eye | issue |
|---|---|---|---|---|---|
| watch | 7.7 g, 8.1 g (was 12.6 g) | 30 of 46 | an even wall in place of a solid back | cell slides 2 to 3 mm; lip a 5 mm shelf; front too thin to print in places | #174, #178 |
| pendant | 1.7 cm³, 2.3 cm³ | 58 of 66 | every part placed by loadpath itself; even wall | cell stands on the board's chips and leans on the loose magnets; seat follows every chip; nothing joins the halves | #178 |
| room sensor | none holds | | | the board's seat lies in the front half and its loads in the back one | #192 |

No half of this round has the part of its lip that crosses the seam: the ribbed solid was cut to the half's own skin. The
eye missed it, since both halves are drawn closed; the `seams` check in the score now finds it.

## 2026-12-31, ribs with a seat and a stop (d21eb195)

The room sensor, drawn with the thinnest wall to show the layout, not shown to hold its loads. It is the first loadpath
interior here that looks like a product's: thin ribs with a step for the board, press ribs coming down from the front, no
blocks. Two stops are cut off at the seam, below where the board they are for would touch them (#192), and nothing closes
the halves.

![room sensor, the maker's above](images/interiors/room-sensor-ribs.png)

## 2026-12-31, evening: parts glued, screwed and held as their makers do (749821a8)

| product | plastic, and the maker's | score, and the maker's | better | still wrong, by eye | issue |
|---|---|---|---|---|---|
| pendant | 1.55 cm³, 2.34 cm³ | 62 of 77, 65 of 67 | both halves finished, an even 0.8 mm wall with a few ribs, safety 4.8 and 10.8 | nothing keeps the lid on (the maker's is a ring snap); the motor can swing; the cell stands on chips; two slender rib ends and pointed stumps | #199 |

![pendant, along](images/interiors/pendant-31dec-long.png)
![pendant, across](images/interiors/pendant-31dec-across.png)

Eye and score agreed on every one of these. What the round before called weak ribs was mostly the reading, not the part:
glue read as a couple on two rib tips (3,100 N), a round board wedged for want of friction, a rib missing a slice in the
model, and the whole product held at one 6 mm spot, which took every twist (a watch's back: 0.75 of 1.5 at 7.7 g, 2.69 at
5.1 g without it). When one spot fails and a thicker wall does not help, read the forces there before the wall.

## 2026-12-31, night: the pendant closes (6dbc7a4d)

| product | plastic, and the maker's | score, and the maker's | better | still wrong, by eye | issue |
|---|---|---|---|---|---|
| pendant | 1.59 cm³, 2.34 cm³ | 65 of 73, 65 of 67 | two lip snaps hold the lid (weakest 1.59, in the pull); the lower half reads as a drawn part: clean lip, two thin ribs | a crowd of ribs round each glued magnet, where the maker has a pocket; the cell rests on foam over the chips; the board has 0.05 mm to the wall | #205, #206 |

![pendant, along](images/interiors/pendant-31dec2-long.png)
![pendant, both halves from inside](images/interiors/pendant-31dec-inside.png)

The score was wrong once: it failed 96 mm³ of wall at 0.48 mm that a ray reads at 0.80 to 0.82. It now asks the part's own
surface (ea084b21). It also never saw the 0.7 mm foam pad the design plans under the cell; a pad under a hard-cased cell is now a
warning and a part to buy (4587b12f).

## 2026-12-31, late: closing and holding, one fault behind the other (5cf985b9 to 32e70b77)

| product | plastic, and the maker's | still wrong, by eye | what came of it |
|---|---|---|---|
| pendant | 1.63 g, 2.4 g | each magnet has one clean ring now; the rings' feet stood in the cell; the motor's ribs all on one side of its middle, so it tips 2.9 mm toward the cell | rings cut back (744ef709), motor on tape (#209, 1772beab), bars no thinner than asked once meshed (4f488034) |
| watch front | 2.78 g, 4.8 g | two fingers beside the USB socket, 7 mm out from the side wall, take the plug's 20 N across their thin way: 0.69 of 1.5 at any wall | #203: the back's floor is the place for them |
| room sensor | not closed | a snap bar round a corner drawn longer than it was sized; then its post, bent across the layers, broke at half the pull; the cover held by 1 N on a wall | 2fa81d1c, 32e70b77, #208 (cf981132) |
| dev board case | none | no snap found, where the maker has four | #207 |

![the pendant's lid, before and after](images/interiors/pendant-31dec3-lid.png)
![the watch front from inside](images/interiors/watch-31dec3-front.png)

The lesson of the night: thicker walls never cured a case that stood still while the wall grew. Each time it was one small piece
that the plan had sized by another rule than the tetrahedra read, and it could be found from where the stress peaked.

## 2026-12-31, last: a full score that was not enough (97bbeda4 to 0107f738)

The 67 mm sensor puck (17.4 g, nylon) was the first to score 51 of 51. By eye, before its score: the best interior so far, with even
walls, a clean lip, the motor in a plain ring and a pad under the cell. And not one to show:

- two ribs 0.6 mm apart on the base and a post 0.8 mm from a web on the cover, slots that keep their powder;
- saw-tooth tops, about 0.5 mm a tooth, on the cover's sloped webs;
- one web from wall to wall on the left and four short pieces for the same work on the right;
- two free posts on a sharp foot, beside webs with a round one (sound: 0.11 of their strength).

![two ribs 0.6 mm apart, and a saw-tooth rib](images/interiors/puck-67-31dec-slot-and-teeth.png)

The score saw none of it (#214). It has since gained `slots` and `teeth`, which fail this puck (f576bd3b), and ribs that close become one (57dfc1b0).

**The room sensor's snaps** showed two things a beam formula leaves out, each found by solving one bar alone on 0.2 mm cells (5 N):

| the bar | peak, MPa | on tetrahedra |
|---|---|---|
| slit with a square end | 38.7, in the corner where slit, bar and post meet | 1.29 of 1.5 |
| slit with a round end (ffd0d5c9) | 26.0 | 1.18: the layers slide first, 14.2 against a bond of 18 |

So a bar in a half printed flat is now sized for the bond between its layers too (0107f738).

**The pendant and the dev board case** had no place for a snap that bends inward: it needs about 2 mm beside the board, and they have 1.7 or less.
The snap where the outer wall gives (ec25f35b) came of that.

## 2026-12-31, the pendant shuts (ec25f35b, a67837ab, 068755ae)

**Not buildable as laid out, found after this was written.** The maker's cell is soldered to the board: its two tabs run down as stiff
0.4 mm pins into two holes. The brief had left the two free, and loadpath turned the board 90 degrees under the cell, so the pins
miss by about 9 mm. No reading saw it, and neither did I. The brief now places the two as one. What follows holds for the
walls, the closure and the edges, not for the layout.

![the maker's pendant and loadpath's, the same cut](images/interiors/pendant-31dec4-long.png)

| | housing | parts | closes | weakest load |
|---|---|---|---|---|
| the maker's | 2.34 cm³ | 3 | snap and glue | not read |
| loadpath's, nylon | 1.54 cm³ | 2 | two teeth in windows in the lip, the outer wall gives: 2.3 of 1.5 | 12.7 of 1.5, the snap pull |

By eye, before the score: one even 0.8 mm wall, ribs only where they stop the cell, a whole ring round each magnet but for the
side the cell passes, and nothing that does no work. Two faults, both edges traced on a grid that rounds a sharp corner:
the lip's top was ragged by 0.1 mm (cut flat since 492639df), and the wall drooped over the last cell before an opening
(level since 068755ae; this pendant's round opening keeps 0.07 mm from the mesh that trims its skin).

The score, 82 of 88: five misses are the light, which has 0.08 mm round it in its hole, as the maker drew it. The sixth, a lumpy
wall on the cover, is wrong: the wall there is flat to 0.02 mm, and what it flags is the line where a flat seat meets the dome.

## 2026-12-31, late: the first one to show (1239ae96, corrected at 79411363)

**The Raspberry Pi 3 case is a drawn part, but its first version was not the maker's outside.** Its slots and ports had square corners
where the maker's are round. This review missed it and Connor saw it. Two causes, and one reading that should have said so:

- The brief drew every opening as a box. Openings are now read off the maker's own file (`mouth`), in all the products here.
- An opening that wraps over an edge was cut 1.7 mm too long, because the wall beside it was swept away with it (9b170482).
- No reading compared the openings with the maker's. `python -m loadpath.evals.interiors` now does, and with `--built` it reads the delivered
  parts. On this case: 0.0 mm² shut and 0.0 mm² opened, 0.25 and 0.5 mm deep, everywhere but the underside.

![the maker's beside loadpath's, same camera](images/interiors/pi3case-radii.png)

Inside: one even 1.5 mm wall with a round inside every corner, small ribs that carry the board and locate it, posts from the cover that
keep it down, six snaps in the lip, no screws.

![both halves, from two sides](images/interiors/pi3case-31dec-halves.png)

| | housing | parts | closes | weakest load |
|---|---|---|---|---|
| the maker's | 30.2 cm³ | 2, and 4 screws | the plate slides into the hood | not read |
| loadpath's, PETG | 24.0 cm³ | 2 | six snaps | 5.5 of 1.5 |

78 of 79 readings on bac12537, same shape and weight: a 0.15 mm step deep behind a USB opening is the miss. Most of the saving is the wall: 1.5 mm for the maker's 2. The underside differs on purpose: the maker's sliding plate
leaves a joint line and two grooves there, which a snapped case has no use for. It is not printed. The wall is the brief's and more than the
loads ask for, and the snap bars bridge a 2.1 mm slit that wants a little support.

**The board case** held 53 of 54 at 6.0 cm³ for the maker's 8.1. Its brief had cut the button and pin holes twice as deep as the wall, and
each got a needless tube. Drawn right, the board gets twelve side ribs that leave no place for a snap (#166).

**The Raspberry Pi computer** went 7 mm off its nine socket holes, because any place with the holes somewhere in the computer's bounding box
was as good as any other. It now goes where its maker put it (7fdd59b0), and one rib is all that holds it (#166).

## 2027-01-01: whole products again (e642bf65)

| product | plastic | score | by eye | cause, and the fix |
|---|---|---|---|---|
| pendant | 1.51 g | 87 of 90 | back half clean; the cover has a crowd of ribs by the light and motor, and a ragged pocket in the wall | the board has 0.04 to 0.11 mm of play and needs 0.36 (#166) |
| watch | 7.1 g | 60 of 84 | back clean; the front holds now, 1.86 of 1.5 where its socket fingers read 0.69 (#203); each button's flange stands in a collar of plastic | its brief drew the button holes 2.3 mm deep in a 1.2 mm wall, so each got a tube. The score also asked the cover for screw holes, where the screws run through the back into the board, as the maker's do. 5a1b420a |
| dev board case | 10.6 g | 57 of 60 | **not good**: the base is a block with a dish in it | its four snap straps were drawn 0.23 mm thick of 0.8, the strength mesh lost them, and the undesigned block was delivered. 206852cf |
| Raspberry Pi computer | base only | stopped | the inside of its round corner is fluted, 0.29 mm deep in a 1.6 mm wall | what comes off beside a port was read off a coarse grid. cb4b1f16 |
| room sensor | back only | stopped on loose crumbs | wavy webs behind four of the air sensor's ribs | 3113df62, 6b2b3d38 |

![a snap's strap, before and after](images/interiors/devboard-snap-strap.png)

57 of 60 was the score of a block. A part the designer gave up on now fails and says which load met nothing (799832f8).

**The dev board case again, in full (6eefc8a3): a good inside, not finished.** An even 1.2 mm tray with four snaps and eight small stops, 5.3 cm3 of
plastic where the maker's has 8.1, outside as the maker's, safety 1.83 and 1.69 of 1.5, 59 of 61. Left: the straps are 0.8 mm where a filament
part needs 1.0, the USB-C hole is a rectangle as the maker's is, and the lid can slide 0.45 mm one way along the box and 0.80 the other
before its lip stops it (the maker's: 0.3 to 0.4 both ways), which would show as a step at the seam. The day after, its lid stops 0.44 mm each way.

**The pendant again, in full (cd7c61da): 97 of 99, 1.48 g, safety over 8.** Both halves are plain 0.8 mm shells with short stops, and the
light sits in the case. Left: the motor can swing until its far edge is 2.9 mm off, and the cell stands against the charging contact
as the brief draws them, with none of the 0.36 mm two printed parts want (the maker's stack has 0.1). By eye, the ribs behind the motor were
notched by a hair of room kept for a lip that was not there (bd99775e). The score also called the corners of a stepped stop a saw edge,
which they are not; the puck's real ones still fail.

**The watch's back gave up again** and went to the slow optimizer: its lip, cut by the parts beside it, was left as two blades 0.4 mm thick, and
a drop landed on one (cd7c61da). Run again in full it reads
73 of 85, back 4.70 g and front 2.23 g, both halves holding, and still no working product: the ledges under its board were shaped round the
solder joints with no play, so the board could not be put in (012e207b). Its front also kept a flap 0.3 mm thick, the top of a wall the seam
cut just over a groove (3174ed4e). The score called its window shut by those ledges, which stand behind the display (bb82bdf9). By eye the
back is a clean ribbed tray; each button in the front still stands on a heap of overlapping posts (#166).

**The watch a second time, 78 of 88** (2c800167): back 4.86 g at 4.76, front 2.16 g at 2.50, the posts gone and the board with its play. Two
fails were the score's own: it kept the back still and asked the front to rise past the board, though the back comes off and the board
after it (e65da69b), and it read the front's ledges as stubs of the back's lip (1ffc1bab). Left: two ledges 2.7 mm apart with closed
pockets between them, a lumpy front wall (17.5% of it, limit 15), the lower buttons' play, which the exterior sets, and the USB socket
1.9 mm inside its opening, which the maker's has too.

**The room sensor, both halves in full** (structure thread's run, 2027-01-02): front 12.2 g, back 9.8 g, 22 g where the maker's are 8.8 and
26.5. By eye the cleanest inside so far: a thin even wall, plain ribs that stop where nothing needs them, four small crosses under the
board's corners and two webs behind it, every slot open and every hole like the maker's. Two of its fails were the score's own: the blunt
crease inside its chamfer read as a lumpy wall (18%, now 11.7%), and one clamp nobody could measure read as "does not go together"
(0cdb5b2a). Its full score on the corrected reading is 80 of 82: its USB socket sits 1.3 mm inside its
hole, and pulled toward -z at its worst size it is short.

**The Raspberry Pi computer, in full for the first time** (2027-01-02, MJF nylon): base 10.6 g and cover 48.1 g, 58 cm3 of plastic where the
maker's three parts have 80, both holding (safety 9.5 and 12.8; the thinnest walls the process makes already carry it). By eye: clean posts and
crosses under the board, every port hole like the maker's, and a row of six posts closer together than they need be. The score is 69 of 74.
Of what it failed for, three were loadpath's to fix and are fixed on main, not yet run again: 11 mm of the seam's lip was drawn 0.4 mm thick,
because a panel the cover carries went past it as the halves closed and only the base's parts were asked about; the base, a ring, was read as
a 132 mm plate that warps; and the Pi was read as shut in behind the two clips that hold it. The brief had square-backed hooks, so it never
opened again: now they slope. The base's wall was
0.15 mm thinner in a band round its window, which read as lumpy (23% of its face, the maker's ring 1%): a cut that ends 0.02 mm behind the
wall was read 0.2 mm off, and the wall stepped back from it. Fixed too.

**That 69 of 74 does not count** (found 2027-01-02, on the run after it). The boards sat 6.9 mm forward of the maker's place: the USB sockets
half behind the wall beside their holes, and the front board outside the case, so the base could not have gone on. The score has no row for a
part that names its openings with `through` (#165), and the look by eye above compared the holes with the maker's and not what stands behind
them. The layout had traded the sockets for a screen 5 mm nearer its window; 75b33c77 puts the boards 0.8 mm from the maker's place. To judge
again from a new run. What a look by eye has to include from now on: the parts drawn in the closed case, seen through each hole.

**The Raspberry Pi computer again, boards in place, 73 of 76** (2027-01-02, a92cbb23): base 19.3 g and cover 37.4 g, holding at 12.1 and 11.5
on the sizing's tetrahedra (the machine restarted during the cover's closing check of its load cases, so that one is not done). By eye: every
socket behind its hole, four posts tied to the walls and two plates where there was a row of six posts, one even wall, every hole like the
maker's. The boards lift straight out of the base and, closed, move no more than 0.3 mm any way. Left: the two plates that stop the Pi run on
past it and end flush on the side board beside it, 0.01 mm of play where 0.36 is needed, so about half would jam (#166); a 4 mm rib edge in
the base that hangs as it is made; and the cover's 117 mm panel, 1.9 mm thick, which may bow.

**The pendant again, its motor glued, 104 of 105** (2027-01-02, 6960a964): base 0.66 g and cover 0.79 g, holding at 8.3 and 15.8; 1.43 cm3 in
two parts where the maker's three have 2.34. By eye: round cups for the magnets, four posts for the board, the motor on edge against a face
on the wall, every hole like the maker's, and nothing inside meets plastic where it should not. The miss is ours: the board has no play up
and down between the base's ledges and the contact glued in the cover, where the maker's own case, scored the same way, has 0.23 mm (#166).
The maker's scores 106 of 110.

**The watch a third time, 88 of 95, not ready** (2027-01-02, 31b88f08): back 5.24 g at 5.48, front 1.94 g at 2.56. By eye the back is a clean
ribbed tray. The front is an even wall with its button clips standing free, but its window frame is cut back 0.46 mm beside the USB socket, to
an edge 0.4 mm thick on the face that is looked at. The cut lets the board in: it slides 0.3 mm aside and goes out through the window, which
is the maker's way too, and the maker's frame is whole there. At the worst sizes that way is still 0.5 mm short, so the score says it does not
go together (#166). Also left: 0.11 mm of play at the two left buttons where 0.36 is needed, which the exterior sets; the USB socket 1.9 mm in,
as the maker's is; and 6.5 mm2 of support in the back that no tool reaches. The seventh miss was the brief's: the strap groove's edge had teeth,
traced on a grid where the maker's runs clean. The maker's own faces are kept since 0de801f0; not yet run again.

![the watch's front: from inside, the window's cut edge, and the clips](images/interiors/watch-2jan-front.png)
