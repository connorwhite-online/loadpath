# The interior standard

An enclosure is done when its inside passes this, as well as every strength
check. `enclosure --run` grades it, and a product that fails says so first:
`"ok": false, "summary": "not done. INTERIOR FAILS the standard: ..."`.

`loadpath interior` reads a finished product, the printed parts and the
bodies of what goes in them, and says how good the inside is: whether every
part is located and held, has room for tolerances, lines up with its
opening, goes in, comes out and stays shut, and how the plastic and the
space are spent. An interior can pass every strength check and fail all of
these. What a pass promises about parts going together, and how often it is wrong, is [FIT.md](FIT.md).

```
python -m loadpath interior puck-out/enclosure          # what `loadpath enclosure --run` wrote
python -m loadpath interior product.json --out report/  # any product, loadpath's or not
```

It writes `interior.json` and, in `sections/`, a picture per component: the
product cut on three planes through its middle, with how far the component
can slide each way before something stops it (red where it is not located).
Exit code 0 when everything passes, 1 when something fails, 2 when the
product cannot be read. `enclosure --run` runs it too: the result is under
`interior` in `checks.json`, and that file's `ok` needs it.

## The product file

```json
{"name": "tray", "exterior": "outside.stl",
 "parts": [{"id": "base", "shape": "base.stl", "process": "sls", "material": "pa12"},
           {"id": "lid", "shape": "lid.stl", "process": "sls", "material": "pa12", "held": "snap"}],
 "components": [
   {"id": "board", "shape": "board.stl", "mass": 0.008, "tolerance": 0.2},
   {"id": "usbc", "shape": "usbc.stl", "installedOn": "board", "alignTo": {"opening": "usb"}},
   {"id": "cell", "shape": "cell.stl", "kind": "pouch-cell", "growth": 0.5, "held": "tape"}],
 "openings": [{"id": "usb", "inward": "+y"}]}
```

Everything is where it sits in the closed product, in mm. `installedOn`
parts move as one. `external: true` marks a door or cover given as a
component. `held` says what fastens it (a screw, tape), and is a claim that is
checked (below). `insertFrom` is a way in
with more than one leg, as an enclosure study writes it. A taped or glued
component comes away with the printed part it lies on; name another with
`installedOn`. `pads` names the foam a cell rests on, by direction: `{"-z": {"on": "board", "free": 0.7, "area": 256, "kPa": 40}}`,
mm free, mm^2 and kPa at a quarter squeeze; an enclosure's own plan is read. `connector: "usb-c"` says which plug a port takes (read from
the id when it says USB-C). A part whose
material and process have no published accuracy needs `accuracy` (+- mm).

**`held` is looked for in the shapes** ([fastened.py](../loadpath/fastened.py)). For a `screw`, a line of holes is found that one can
be driven along: it passes the first, its head has a face, its thread bites in the last, it is long enough and stops before the hole ends,
and the head and driver have a clear way in. Say which screws are meant and only those are read:
`"held": {"by": "screw", "screws": [{"size": "M2.5", "head": [4, 4, 21], "toward": "-z", "length": 8}]}`, where `head` is the middle of the
face the head bears on and `toward` the way it is driven; without `length` the stock length that suits is named. One entry
with a `size` and no `head` says what the screws are and leaves their places to be found. `headDiameter` (default
ISO 4762's), `insert` (a heat-set insert's outside, mm) and `into: "nut"` are optional. `glue` and `tape` need a face within 1.1 mm (`layer`),
a `press-fit` interference. What the shapes refute holds nothing; what they cannot show (a magnet, a clamp) is `unmeasured`. A component
that is itself printed can give its `process` and `material`. A `snap` is still taken as said here.

Three more fields sharpen the reading. `wires`, `[{"from": "cell", "to":
"board", "diameter": 2}]`, says what has to be wired (an enclosure's own
`wires` are read, each end at its port and the way it leaves there; an end may say so itself with `{"component", "at", "direction"}`); `minBendRadius` and `length`, mm, sharpen it. Every part that takes current has to be joined to
the rest by a lead or, said in one word on the part, by its own contacts (`joint`): what both have to say is in [WIRES.md](WIRES.md#every-connection-said). A connector says what plugs into it with `mates`,
`{"toward": "-x", "size": [6, 8, 5], "travel": 4, "cable": 2}`: `toward` is the way the plug goes on, `size` its extents
along x, y and z where it stands out of the socket, `travel` how far it slides before it is off (left out: all of `size`), `cable` its width in mm or
a cable of [WIRES.md](WIRES.md), `leaves` the way the cable goes if not straight back, `at` the middle of the socket's mouth if that is not
the middle of its face. `family` (`jst-ph`, `jst-sh`, `qwiic`, `u.fl`, `ffc`), or that name in the id, gives the sizes. `wall` is the wall the product is drawn with, mm (an
enclosure's `skin`). `press`, `[{"face": "+z", "force": 30}]`, is a push the
case takes in use, N. A part's `build` (`"-z"`) says which way it is printed.

## The report

```json
{"format": "loadpath.interior/1", "ok": false, "summary": "...", "passed": 14, "judged": 23,
 "measures": [{"id": "holding", "verdict": "fail", "passed": 0, "judged": 4, "sources": ["fit"],
   "rows": [{"subject": "board", "value": 5, "unit": "directions", "limit": {"min": 6, "within": 0.721},
             "verdict": "fail", "why": "...", "fix": "...", "directions": {"+y": {"state": "loose", "by": "shell", "gap": 11.85}}}]}],
 "sources": {"fit": {"what": "...", "from": "..."}}, "pictures": [{"subject": "board", "path": "..."}]}
```

A row's `verdict` is `pass`, `warn`, `fail`, `unmeasured` (it could not be
read: never a pass, and `ok` is false when a whole measure is) or `info` (a
figure with no limit that a source or a derivation gives, so no verdict).
New measures and new row fields may be added; these names will not change
under the same `format`.

| measure | what is read | limit |
|---|---|---|
| `holding` | how far each turn about x, y and z moves its farthest point before a stop | 2 x floor held; later warns, never fails |
| `holding` | each direction: how far the part slides before it meets a stop; a stop is a printed part, or a component itself held that way that is no lighter than what leans on it; nothing leans on a pouch cell, and a cell stands on no other part's chips, but a foam pad the design plans there (`pads`) that is squeezed to between a third and all of its free thickness stops a hard cell, as a warning: it is a part to buy | 2 x floor, plus a cell's `growth` |
| `clearance` | play across each pair of stops; depth of any part inside another | at least floor, plus a pouch cell's `growth` (10% of its thickness where not given), which tape or a clamp does not excuse; play that printing closes to under that warns (`closes`, mm); less warns with the share that jams, under floor / 3 fails (warns where a fastener pulls two parts onto it) |
| `clearance`, made parts | for every two: least gap and shared volume of the solids (`shared`, mm^3), and the ways one lies on the other, which is a seat and not a rub; for every two or three that stop one another along an axis, the room in all, what screws and snaps leave included | no shared volume over a meshing error (0.03 mm thick); the room at least what the parts' accuracies and printing take, with the share that is too tight; a stack a screw or a snap draws shut warns and never fails |
| `openings` | the port's face against the opening in front of it: centring, room round it (round its mouth when it stands behind the wall), share covered | floor |
| `openings` | plug reach: how far the port's face is inside the surface | USB-IF: 0.2 mm, at most 0.45, or an opening the largest overmould goes into with the wall's edge and the socket's place on its board at their limits; a warning where it goes in only as drawn. What stands farther out beside the opening, within the overmould's 12.35 x 6.5 mm, stops it too |
| `openings` | each opening the brief drew, slot by slot, against the housing alone (the dome or socket that fills it does not count) | at most 10% of a slot filled |
| `openings` | shape: the outline of each hole in the delivered parts, cut every 0.2 mm through the wall, against the one drawn: material standing in it, or wall missing beside it (`featureshape.py`); what lies behind a part that fills the hole (a display in its window) is not read | a tenth of the process's accuracy zone (0.06 mm for SLS), at least 0.05 mm |
| `openings` | square opening: a rectangle in front of a part that ends round (USB-C); a warning where the exterior draws it so | the same |
| `assembly` | taken apart one body at a time, so one working order for the whole product: straight pulls, the given way in (walked with its turns), up to three slides and a pull, a tilt and a slide, or turning while sliding; a declared snap may flex past its undercut if a beam as long as the part could; what closes the product is fastened. The play left across the whole way has to take the part at its largest and the made faces at their worst | below what a seat may be drawn with fails, below the worst sizes warns, no way found is `unmeasured` unless the part is shown to be shut in |
| `pieces` | bodies in each part; the rest is read on the largest | 1 |
| `seams` | each printed part against the others: how far it slides before a lip, tongue or groove stops it | within 2 x the two faces' accuracy, every way but the one it comes off; screws may do it instead. How much of the seam one part covers behind the other's wall, and in how many pieces, has no limit (makers' cover 12 to 100%); a lip the design drew may leave no stub, shorter than twice its height ([lipruns.py](../loadpath/lipruns.py)). Also whether they close and each snap engages: [FIT.md](FIT.md) |
| `walls` | the thinnest wall the process can form, and flat walls at their drawn thickness; spread of thickness | the process's minimum wall; a filament skin flat on the bed, 0.5 mm |
| `lumps` | printed: the share of a part that hollows could take out and leave 2 mm all round. Moulded: the largest ball that fits, against the wall | printed 1%; moulded 1.25 of the wall |
| `smooth` | the inner face of each outer wall: the share that neither runs straight nor follows the outside, bent gently (radius 10 to 50 mm) | 15% |
| `shelves` | sheets across the way the product opens, farther than 3 of their thickness from what carries them, with nothing resting there | 1% of the part |
| `material` | plastic divided by the outside it covers, for the whole and for each part | whole 2 mm, part 3 mm; with `wall` given, no more than 1.69 of it either |
| `press` | a push on each unbacked stretch of outer wall, as a clamped plate, against the gap behind it and the part's own play | nothing behind is squeezed at 10 N, or at `press` |
| `slots` | powder-bed parts: air between two ribs of one part, narrower than the thinner of them and deeper than it is wide, with nothing in it, unless the same gap is wider than the ribs above its blended foot; listed and not judged for other processes | none |
| `teeth` | sharp edges that turn to and fro five times or more in a row by over 0.25 mm: steps of a grid | none |
| `sags` | a rib's free edge that bends one way for 4 mm or more while it leaves the outside: it hangs or curls | none |
| `ribs` | each flat rib, web and inner wall: its top, ends and foot against a smooth line, its sides against a flat; each round boss or hole that stands clear against a circle (corners are not read) | 0.05 mm, over it warns |
| `lowRibs` | ribs no taller than the wall they stand on is thick: how stiff they leave it, against the same plastic in an even wall, where they are over 1% of the part and nothing bears on them | what the wall varies by as made, 0.05 mm: 1.12 times on 1.3 mm, under it warns |
| `posts` | each peg, stub or short rib that stands free inside, pushed sideways at its tip as a cantilever | taller than 3 of its thickness, it must take 10 N; a warning where it may be a snap's own arm |
| `wiring` | each plug inside: its place, its travel on and off when it is reachable, the fingers on it, its cable's bend; each lead: a route at its width and least bend with the product closed, away from what the last part sweeps ([plugroom.py](../loadpath/plugroom.py)); all leads at their own lengths: a place for the whole of each, clear of the others, the last part home on them as they spring up, and what they pull on each joint ([leadset.py](../loadpath/leadset.py)); every connection the product needs, and each lead's ends, joints, thickness, length and bend ([wiringneeds.py](../loadpath/wiringneeds.py)) | nothing left unjoined: a part that takes current with no lead and no `joint` is `unmeasured`, never a pass; nothing in the way at the worst sizes; a large finger (23 mm) each side, less warns; a pouch cell with no `wires` needs a pair of AWG 28 leads |
| `vents` | each opening named a vent, an air hole or a louvre, with no component of its own in it: what of it is open with the parts in place, what stands in it, and whether the air behind it is the air the heat is made in. Each component with `watts` or a `maxTemp`: how hot it gets with all the product's heat on, what the vents take out, and what it would be sealed ([interiorvents.py](../loadpath/interiorvents.py)) | 2% of a vent open; a component's own `maxTemp`, else `info` |
| `service` | what has to come off before the battery does | nothing glued; glue on the cell itself warns |
| `space` | how much of the cavity is filled, how far off centre the contents are, plastic | none: `info` |

### What nothing can offset

`holding`, `pieces`, `seams` and `assembly` make it a product at all: each part
is held, nothing is loose inside, the halves locate each other, it goes
together and stays shut. The report's `mustPass` lists what fails of these, and
the summary starts with it: `NOT A WORKING PRODUCT: battery not held; ...`,
however many other readings pass. One of these that could not be read opens it with `NOT SHOWN TO WORK: not checked: assembly` instead.

`floor` is the play a seat needs so the part goes in when both come out at
their tolerances: the root sum square of the process's accuracy and the
component's. PA12 by SLS (+-0.3 mm) and a routed board (+-0.2 mm) give
0.36 mm; Formlabs' own figure for SLS faces that mate is 0.2 to 0.4 mm.
A seat drawn with that play can come out with twice it; more than that is
a loose part, not a tolerance. Every source, with the date it was read, is
in `loadpath.interior.SOURCES` and in each report.

## Where each limit comes from

| limit | value | source (read 2026-12-31) |
|---|---|---|
| play across a seat | floor to 2 x floor | derived; Formlabs' 0.2 to 0.4 mm for SLS faces that mate agrees |
| USB-C face inside the wall | 0.2 mm, at most 0.45 | USB-IF compliance document 1.2, pages 46 and 59 |
| thinnest wall | by process and material | `processcheck.RULES`, Materialize's table (`dfm_reference`); milled: Hubs, 0.5 mm metal, 1.0 mm plastic |
| a milled corner, slot, bore or undercut | a 2.5 mm cutter, 4 diameters out of its nut, makes it as drawn; past that warns, and a slot past 30 fails | Hubs, by `interiormill.py` (below) |
| skin flat on the bed | 0.5 mm | Prusa's own 0.4 mm nozzle profiles, `bottom_solid_min_thickness` |
| rigid plain wall, whole product | 2 mm | Sculpteo, MJF PA12: 2 mm for rigidity |
| thickest plain wall, one part | 3 mm | Materialise, SLS PA12: 2 to 3 mm for a hollowed model |
| most plastic on a drawn wall | 1.69 x wall | derived from the ribbing rules: ribs 0.6 of the wall, 3 walls tall, 2 apart (HLH Rapid) |
| moulded wall variation | 25%; over 15% warns | Plastics Technology: 25% amorphous, 15% semi-crystalline |
| lumpy inner face | 15% | a choice: six makers' walls read 0 to 6%, an exact tray with filleted ribs up to 8%, our lumpy ones 18 to 45%. What the flats of a mesh can add to a bend is taken off first. The 50 mm radius strays 0.25 mm in 10 mm, what a printed face can be out |
| a rib off its line | 0.05 mm | a choice, a fifth of what a printed face can be out; seven ribbed halves of ours read up to 0.077 (#223) |
| idle shelf | 3 thicknesses | the ribs' own limit (HLH Rapid) |
| a pouch cell's growth | 10% of its thickness | Jauch, Guide to the Design of Lithium Polymer Batteries, 02-2019 |
| battery removal | no heat or solvent | Regulation (EU) 2023/1542, article 11, from 18 February 2027 |
| push on the case | 10 N | the lightest steady force of IEC 62368-1, annex T |
| wall under a push | w = F R² / 16 pi D | Roark, clamped round plate |

Choices, not sources, and marked as such in the code: play under a third of
the floor fails; a hollow has to save 1% of a part before its absence fails;
10 N stands for a fingertip; the nylon walls stand for every plastic. Some
sources were read as search extracts rather than whole pages; `SOURCES` in
`interior.py` and `interiorstandard.py` says which.

The limits were set with the products below in view, so those are not a test
of them. A maker's part that fails is looked at, and either the reading is
wrong and is fixed, or the fail stands: no limit moves to let a product pass.

A design heavier than the material limit can still pass with a reason: give
`conventional` (below), and a plain shell that needs as much for the same
loads turns the fail into a warning. `python -m loadpath.skinribs
HALF.study.json --out conventional[-half]` in the enclosure folder sizes such a
shell; the report compares each part with it and fails one that is heavier.

## The shared cases can only get better

Each enclosure case (`loadpath/evals/cases/enclosure-*.json`) carries, under
`expect.coarse.interior`, how many readings fail in each measure today. A case
fails if any measure fails more. A measure that is not named may not fail at
all. Lower a number when a fix lands and never raise one; `{}` is the goal.

## What it says of the sensor puck

The puck of [ENCLOSURE.md](ENCLOSURE.md), 29.8 g, passed every check there.
Here it fails, and the sections show why:

- **board**: held only at its connector end; the other end hangs in the
  open, 11.8 mm from the next plastic.
- **battery**: 1.2 mm loose in y, and nothing under it but the door.
- **motor**: nothing below it for 4.7 mm.
- **door**: nothing fastens it.
- **seats cut to the part's own size**: no play for tolerances round the
  board, the battery and the motor, so parts at the large end do not go in.
- The USB port itself is lined up: 0.1 mm off its opening's middle.

## Manufacturing and material

The `making` measure gives support volume in mm³. SLS and MJF need no supports.
For FDM, SLA, DLP and LPBF the slicer uses each part's `build` direction
(default `"+z"`). Set `"supportFree": true` on a part to require zero supports.
Otherwise the figure is a cost estimate with no pass limit. For `"process": "moulding"`
supply a STEP file. The draft and undercut findings carry the DFM rule, measured
value and limit. Optional `pull` is a three-vector and `finish` defaults to smooth.

The `material` row gives the volume of the housing parts in mm³. To compare a
single housing against a conventional shell, add this field to the product file.

```json
"conventional": {"shape": "shell.stl", "study": "loads.json"}
```

Both solids must use the same assembly frame. The verifier applies the study's
material, loads, supports and contact band to both. The comparison fails and
withholds the volume ratio if either misses the safety factor goal. Otherwise
the housing must use no more material than the reference. This compares designs
at a common minimum strength. Their ultimate failure loads can differ.

For each moving group, `pictures[].installed` lists extra sections through
attached components. Arrows show the whole group's travel. On the 52.73 g
first quick puck candidate, four group pictures become five component views
including the socket. The same ten of 23 judged readings fail before and after
adding these measurements. The SLS support volume is zero and the housing
uses 52,210 mm³. No conventional shell was supplied for that run.

A part with `"process": "milling"` (also an enclosure's milled halves) is read by `interiormill.py`, from a mesh and from all six sides. Each
feature a plain cutter leaves is in `findings`, with its place, its size in mm and the fix: inside corners (a warning, with how much stays in them), slots and bores
too narrow for their depth, and undercuts (a warning where a T-slot cutter has 4 times their depth of room, else a fail). One part alone:
`python -m loadpath.interiormill half.stl --material 6061-t6`. Draft on a cast half is not read here.

The measure also fails support that no straight line reaches from outside the
part (1 mm³, as for trapped powder; building along `build`, or the best axis
when none is given: every maker's part reads 0, the smartwatch back's wide lip
389), trapped powder or resin, long thin panels that warp,
and suction cups in a resin vat (`processcheck`).

## Real products beside the puck

Three products that people build, from their makers' own CAD, read
the same way with the same limits (2026-12-31):

| product | pass | plastic over the outside | what fails |
|---|---|---|---|
| sensor puck, `loadpath enclosure` | 27 of 41 | 2.14 mm, of 1.2 mm walls | loose board, battery and motor; no play in three seats; open door; a 13 mm solid lump, 7% of the part; too much plastic; 42% of its inner wall lumpy |
| smartwatch back, `loadpath enclosure` before #173 | | 2.39 mm, of 1.2 mm walls | solid slab: 10.7 g for the maker's 3.3 g; hollows would take out 7% |
| multisensor (FDM, snap fit) | 36 of 37 | 1.84 mm | USB-C face 1.3 mm deep in a 9.6 x 3.6 mm opening |
| TinyWATCH S3 (FDM, screws and a hook) | 58 of 59 | 1.08 mm | USB-C face 1.9 mm deep in a 10.2 x 4.6 mm opening |
| Omi pendant (milled cups round a resin frame) | 98 of 101 | 1.41 mm | a 0.1 mm fin beside the magnet pockets, too thin to mill; 0.36 mm walls in the resin frame, where 0.6 mm is the minimum; three 0.9 mm bores in the upper cup, under the 1 mm Hubs drills. The lower cup has nothing past a mill, and 16 places past a plain cutter: its four 0.5 mm snap grooves take a T-slot cutter |
| Ubo Pod (milled frame, printed cover) | not scored in full | 1.69 mm | material, lumps and walls of the printed parts pass |

The makers' products hold every component; the puck holds none. Reading them
found faults in this check too: a hooked cover, a snap, caps eased by hand, a
board drawn 0.01 mm into its ledge, a port behind the wall, and a 0.5 mm
glowing skin printed flat on the bed were each failed wrongly, and each was
fixed by reading more of the geometry, with a test. The deep USB sockets stay
fails: a plug with the largest allowed overmould stops at the wall (`plug: "enters"` in a brief lets it in, ENCLOSURE.md).

## Not read yet

How far a seat's shelf gives under the part on it (the
strength check loads it), strain in a snap's own hook, turning and sliding at once, leads bent to
shape before they go in, draft on milled and cast metal parts, and how slender a
milled wall may stand.
The skin is never cut: the exterior is the designer's, and a part through
it fails the check instead.
