# Products from the outside in

An industrial designer can stop at the outside. They draw the shape and
the surfaces people see and touch, and list what has to go inside: a
battery, a board and its connector, a motor, a switch. Where those parts
sit, how they get in, what holds them, how the product survives a fall and
how it feels in the hand is all invisible, and it is the work between a
rendering and a product that can be built. `loadpath enclosure` does that
work from one brief, and never touches the exterior.

```
python -m loadpath enclosure brief.json --out out/ [--run]
```

The brief (`loadpath schema enclosure`) is the exterior, its openings,
the components and what the product has to survive:

```json
{
  "exterior": "exterior.stl", "skin": 1.2,
  "openings": [{"id": "usb-port", "shape": "port.stl", "inward": "+y"}],
  "components": [
    {"id": "board", "shape": "board.stl", "mass": 0.008, "rotate": "z"},
    {"id": "usbc", "shape": "usbc.stl", "installedOn": "board", "connector": "usb-c",
     "alignTo": {"opening": "usb-port", "face": "-y", "recess": 0.2}},
    {"id": "battery", "size": [30, 45, 6], "mass": 0.032, "kind": "pouch-cell", "against": "-z"},
    {"id": "motor", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 3.2, "r": 5},
     "mass": 0.002, "near": ["board"], "against": "+z", "held": "tape"}],
  "assembly": ["battery", "board", "motor"],
  "split": {"normal": "z", "at": 3.0},
  "loads": {"use": {"place": "hand"}, "connector": {"component": "usbc", "type": "usb-c"}},
  "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5}
}
```

An opening says where the exterior opens. If the designer drew the port, it is
cut exactly as drawn. If the wall there is whole and the opening is a plain
box, the hole is the outline of the part in it, with the gap its fit needs all
round (`portshape.py`): a USB-C port has round ends though a box was asked, and a
round button gets a round hole. An opening given its own shape keeps it, and the
short way to give one is a slot:
`{"type": "slot", "center": [0, -28, 1.5], "axis": "y", "size": [9.9, 4.1], "length": 4}`.
`openings` in `enclosure.json` says for each what was asked, what was cut, which
part it followed and why. A USB-C port too deep behind a small drawn hole stops the cable's
grip at the wall: that is a warning, and `"plug": "enters"` on the opening lets it in. `"part": "clears"` widens a hole drawn too tight for the part that stands in it. The hole
becomes the largest grip's slot and the sizes' room, and the holes beside it are cut back or
closed so that `minMember` of wall stays round it. It is the only change made to an exterior.
A square port drawn for a round plug, and a hole cut
wider than asked, are warnings.

A port with no part behind it (the socket is not in the brief) says what it is: `"connector": "usb-c"` on the opening
cuts a box as that shell's outline, and keeps the inside clear as far as its plug comes, 6.65 mm past the wall
its grip stops at. Without it, an opening with a USB-C shell's own outline is read as one and said (`"none"` says it is
not), a plain box of that size is asked about, and a connector whose plug length no source here gives is a warning. A study's
`skin.openings` take the same field.

A board can be its KiCad file instead of an STL and a mass:
`{"id": "board", "kicad": {"file": "board.kicad_pcb", "connectors": {"J1":
{"opening": "usb-port"}}}}` reads the outline, every part's height and
mass, the mounting holes it is screwed down by, which edge each connector
faces and the heat its parts give off, and becomes the board, its
connectors and hot parts on it, screw sleeves under its holes and the
USB-C plug loads ([KICAD.md](KICAD.md)).

Install `loadpath[exterior]` (libigl) first: without it a mesh exterior is measured many times slower.

## What it does

**1. It places the parts** (`placement.py`), unless the designer drew
them. Each part, or a group (a board with the connector soldered to it,
drawn in the board's frame), is tried in every orientation it may take
(`rotate`: all 24 quarter turns, the four about one axis, or none) at
every position on a grid through the cavity: the exterior less its skin,
plus the openings a part may reach into. For one orientation every
position is tested at once: the cells a part may not enter (the skin, the
designer's fixed geometry, parts already placed, each grown by the
`margin`) are cross-correlated with the part's own cells by FFT, and a
zero is a fit. Among the fits the rules choose:

| rule | what it does |
|---|---|
| `against: "-z"` | pushed to that side of the cavity: a battery on the floor |
| `alignTo: {opening, face, recess}` | that face of the part out through the opening, on its axis, `recess` mm short of the exterior: a connector in its port, centred by its mating face (what stands within 0.3 mm of its front, not its bounding box) on the port the exterior draws there; a negative `recess` stands it that far out |
| `through: [openings]` | other openings the same part stands out of or looks through: a board with its USB-C in one wall and a lens in the roof |
| `under: {at, direction, gap}` | that face on the line through `at`, `gap` under the skin: a switch under the spot a finger presses |
| `near: [ids]` | close to other parts |
| `ports` and `wires` | the cables between parts, laid as elastic rods for each candidate position: one whose cable is too short or bent past its radius is not a position ([WIRES.md](WIRES.md)) |
| `antenna`, `rf` | a board's antenna (its copper and feed): every candidate layout is priced by what the wall and the other parts do to its port, from the bare board's solved fields, and the chosen layout is solved in full; `rf` says what each other part is to a radio wave (metal by default) ([ANTENNA.md](ANTENNA.md)) |
| `watts`, `maxTemp` | a hot part kept off a part with a temperature limit, and hot parts apart (`placement.heat`) |
| `placement.centerOfMass` | the layout's centre of mass toward a point, or low along an axis |
| `kind: "pouch-cell"`, `growth` | room for the cell to swell, on the side away from where it is held, kept clear of other parts and of plastic: its maker's figure, or 10% of its thickness ("they can grow up to 10% thicker", [Jauch, Guide to the Design of Lithium Polymer Batteries](https://www.jauch.com/downloadfile/5c8fa8421814625c73ecb3a6beacac920/white_paper_guide_to_the_design_of_lipo_batteries_02-2019_en.pdf), checked 2026-12-31) |
| `margin`, `tolerance` | the room kept on each side of a part: `margin` if given, else half the play its seat needs for the process's accuracy and the part's own ([TOLERANCES.md](TOLERANCES.md)): 0.18 mm for a routed board in PA12 by SLS; for a pouch cell 0.52 mm along it, 0.29 across and 0.21 through, `clearance.alongOwnAxes` in the report. A part that has less than that between what stands each side of it, or whose given place is inside the skin, is named in `warnings` and `placement.tooTight` before anything is designed, with how much bigger the outside has to be |

**When a part has less play than a grid cell**, the grid only proposes and
exact distances decide: the part is slid, a small step at a time, to where
its least gap is largest. If that is still short, room is given up in this
order, and each step is reported: the bead the skin leaves round an opening
is cut back where the part needs it (`intoRim`; in a split product every
such bead comes off, so none catches a part on its way in), then a cell's assumed
swelling is reduced (`growthAsked`, with a warning). Clearance is never
given up. A part that still does not fit is refused by name, with what it
meets and the missing distance (`blocked[id].short`).

**When one after another leaves a part out**, all of them are fitted at once
(`jointfit.py`): which way each is turned and which side of which other it
lies are chosen together on boxes that cover the parts, then the solids are
moved to their clearances. What comes out has to pass what any layout does,
`against` and `near` included. If nothing does, the parts are put in again one
after another, in other orders. Where cables, an antenna, heat or a centre of
mass have a say it is the other way about: other orders first, and all at once
only if those leave a part out too.

**When no quarter turn fits**, the turns the form itself gives are tried
(`formturns.py`): the part flat to the form's own large faces, square to the
edges where they meet, then along the cavity's long way, then the nearest of
them all turned a little on exact distances. A wedge takes a cell along its
slope that way. `rotate` still holds: `"none"` stays as drawn, an axis means
turns about it alone. A socket is only turned about its opening's axis, to the
opening's own flat walls. Such a part is reported (`askew`: degrees, and about
what) with a warning, because ribs meet its faces square only when the shell
opens along the axis it is turned about: opened another way they meet a slope,
and their loads are figured as if it were level. A form square to its axes
gives no such turn.

A refusal also says what would do (`placement.growth`, and in the warnings):
"1.6 mm more along z would fit every part (or 0.9 along x, y and z each);
checked by placing them all in that form." The form is lengthened, not
scaled: a straight length is let in where the wall runs straight and no
opening lies, so radii and ports stay as drawn. All the parts are placed at
once with that length as one of the unknowns, and every clearance is read
off the solids in the longer form. The exterior you gave is never changed.
Cables are not laid in it, and `against` and `near` do not count. It takes
5 to 40 seconds, 2 minutes at most; `"placement": {"growth": false}` leaves
it out, a number sets the seconds. When placement missed a layout that
exists, it says that too: everything fits the form as drawn
(`formgrowth.py`, `jointfit.py`).

How small a form still holds a brief's parts is the same question the other
way round: `python -m loadpath.evals.shrink brief.json` takes lengths out,
4 mm and doubling, then halved, until a part has no place or a rule is broken.
Ports, radii, placed parts and press points stay as drawn, and every clearance,
socket, press line and way in is read off the solids each time. Only
the layout is run: no wall, rib or strength.

| product | drawn, mm | smallest, mm | volume, cm3 | what stops it |
|---|---|---|---|---|
| remote | 150 x 44 x 22 | 124 x 44 x 21 | 134.4 to 104.9 (78%) | the board's length, the battery holder's height |
| band pod | 42 x 30 x 15 | 42 x 30 x 12 | 15.9 to 12.2 (77%) | the board under the cell; x and y are curved all along |
| desk hub | 70 x 34 x 18 | 61 x 33 x 11 | 40.2 to 19.6 (49%) | the board's way in, then the wall's curve |
| smart button | 56 x 56 x 17 | as drawn | 33.3 | round and domed: no straight length to take out |

(2027-01-01, to 1 mm, each axis alone and then together. Read with boxes drawn
where the parts go, before the products below got makers' parts: the remote,
the band pod and the smart button do not compare with a run now.)

An opening or a press point outranks the rest: a part lined up with one
stays on its line, and `against` no longer slides it off.

**Where no rule says**, a part goes where the interior has least to carry.
Three lengths in mm, each a lever arm in a landing, are added up
(`interiorlayout.py` has the derivations):

- *carry*: the gap to the nearest wall that can hold it, by its share of the mass;
- *even*: how far it is off the middle of its room, squared, over half that
  room: one long rib and one short one weigh more than two equal ones;
- *spin*: the product's centre of mass off the exterior's centre, squared,
  over the exterior's radius of gyration: what of a landing goes into spin.

Parts go in one at a time, so the best layouts are settled at the end: each
part slides to where those are least with all the others in, and the result
is kept only if everything can still be assembled.

A part that then has to slide sideways on its way in, under an opening's rim,
leaves that side open: nothing printed can stand in the room it came through.
So it is also settled where it goes straight in, and stays there unless the
other place is cheaper with the slide's length added as one more lever arm
(*open*), or is the only one of the two that keeps its temperature limit by
the search's estimate. The speaker's 18650 used to sit 9.7 mm under the
grille's rim with nothing to stop it going back; it now drops straight in and
is stopped on every side.

The parts go in one at a time, the most constrained first, as a beam
search that keeps the best few layouts, so an early choice that boxes a
later part in can be undone. Each position the grid finds is pushed the
rest of the way along its rule and checked on exact distances at dense
samples of the part's surface: the room reported per part
(`roomToSkin`, `roomToParts`) is measured, not the grid's.

`enclosure.json` says why each part is where it is, axis by axis, and what
the exterior has to spare. On the sensor puck as it was first drawn
(84 mm long, one piece with a battery door):

```json
"battery": {"clearance": {"need": 0.3, "source": "half the seat's play at the worst sizes, or as near as its rattle allows: pa12 by sls, +-0.3 mm; ...",
                          "alongOwnAxes": [0.65, 0.4, 0.3]},
            "growth": 0.6,
            "why": {"x": {"-": {"gap": 3.5, "to": "skin"}, "+": {"gap": 3.5, "to": "skin"},
                          "set": "evenly between what is each side"}, "...": {}}},
"usbc": {"port": {"opening": "usb-port", "offset": {"x": 0.0, "z": 0.0}, "gapEachSide": {"x": 1.5, "z": 0.9}}}
```

`spare` is how full the cavity is, how far each side of the exterior could
come in before its wall met a part's clearance, which opening it would cut
into first, and the largest ball of empty space. The puck's parts fill 16%
of it. Each end could come in 14.6 mm, but reaches the battery door after
8.6, so with that door the puck could be about 17 mm shorter. That is for
the designer to act on or not: nothing here changes the exterior.

**2. It keeps only what can be assembled.** A layout nobody can put
together is no layout. In the `assembly` order, a position is kept only
if the part can still get there past the skin, the fixed geometry and the
parts that went in before it. The way in is found in configuration space:
every translation of the part tested at once (FFT again), then flooded
outward from where it sits one straight leg at a time, so the first path
found has the fewest legs (up to four: a board that lifts off its rest,
slides its connector out of the port, then drops out through the door).
Each path is then walked exactly at the part's surface points, and if the
grid was half a cell too generous it is searched again tighter. The path
becomes the part's keep-out (`insertFrom`), swept the whole way, so no
generated material can block it.

A part with no straight way in is tried turning (next section): tilted in
through an opening shorter than it is, then laid flat; a layout every
part slides into is always taken first. `tilt` in the brief
(or on one component) is how far a part may be turned, 45 degrees unless
said; `false` keeps a part to straight slides.

`enclosure.json` then says the whole assembly as numbered steps a person
can follow (`assembly.steps`), each part's moves in the order they go in.

**3. It holds each part on every side** (`loadpath/mounts.py`). A part can
move six ways and something has to stop each one. What can do it follows
from how the part goes in:

- *Below and beside it*, ribs: thin plates standing on the inside of the
  wall, square to the part's edge, with a step it sits on and a stop next
  to it. They print and mould without undercuts.
- *Above it*, ribs from the other half that come down over the same places,
  so a squeeze goes through the part's edge and not across a board. In a
  one-piece shell, a clip that springs over the edge instead. Round an upright
  cell the clips are curved arms with a lip over its rim, each on the front of
  one of its ribs and as wide and thick as its drops ask
  ([picture](images/interiors/upright-cell-arms.png)).
- *Behind a part that slid into its port*, a finger it holds bent aside on its
  way in, and that springs in behind it once it is home
  ([picture](images/interiors/slid-board-fingers.png)).
  What a part bends aside like this stands in its own way in on purpose, so
  the sweep above leaves it uncut (`springs` on its keep-out). Cut by it, the
  finished speaker lost the teeth that were drawn to hold its amplifier.
  `pathsIntoMounts` in `enclosure.json` says what any bore or way in still
  takes off a drawn holder (mm^3); it warns from 0.5.
- *A cell under a board*, nothing that presses on it: tape on the floor under
  it, raised where the cell stands clear of it, listed for you to buy.

Ribs stand where they bend the part least (0.21 of the edge from each end
for two). The gap beside a part is the least that still lets it in with the
printed distance and the part both off by their tolerance, by root sum
square, shared between its two sides. Each drop, plug and squeeze is a force
and a moment on a rigid part, and the ribs, which only push, share it. Each
rib is then made deep enough for bending at its foot and of its stop,
tipping, buckling and bearing. Where one cannot be strong enough it is left
out if the others hold without it, or another is added.

`holds` in `enclosure.json` says in one place whether every part and the seam hold by
this arithmetic, and names what does not.
`holding` in `enclosure.json` lists what stops each part each way, the gap,
the load and the safety factor. A way nothing can stop is a warning that
says why each feature did not fit: give the part's fastening (`held: "tape"`,
`"screw"`, `"glue"`) or change the way it goes in. Two things are bought rather
than drawn, and listed with what they must carry in a drop: tape for a
cell under a board and for a motor that no hook or rib can keep in place
(`tape`), a collar for a foam strip squeezed all round a part that stands in a hole of the wall
(`held: "foam"`, an air sensor in the back: the strip's hold and what it needs are in `foam`), and a foam pad where nothing printed reaches a part (`pad:`). `mount: "holes"` puts a
board on its own screw holes. `mount: "cradle"` asks for the older mount, a
preserved tray under one face (`mount.side`) that carries the part's weight
but does not stop it sideways.

With a `split`, the ribs are drawn after the cut and its joints are chosen
(SHELLS.md), each in the half that has the wall behind it, and the lip
breaks to let them through. `assembly.steps` then fills each half in order
and closes them, and `assembly.service` says whether the product opens
again: snap hooks with square backs hold until they break, so one that must
open needs sloped backs (drawn by themselves over a battery where there is
depth for them, SHELLS.md) or screws.

**4. It writes the loads.** Say where the product is used, `use: {"place":
"table"}` (or `wall`, `hand`, `pocket`, `worn`), and they follow from its
own weight and plug: it stands, two fingers lift it, and hold it by the
sides away from the port while the plug is pulled out, and it falls only where it is carried (`drop: true`, or
a height in m, where you know better). The push that snaps its halves shut
and the pull on their joints come from the snaps. Walls are then as thick as
that needs or the process can make, and no thicker: nothing asks for the
stiffness of another product, or for a press nobody measured. `enclosure.json`
says why each load is there (`use`), and each design's own report which load,
or which least thickness, sets each face of the wall (`sets`). The numbers
behind it, and which of them are assumed, are in useloads.py. With `use` in
place of 300 g drops and a 150 N squeeze, the base of `examples/enclosure`'s
puck goes from 13.7 g to 9.6 g.

`drop: {g, faces}` adds a case per face the
product can land on: every part's mass at `g` toward that face, carried
through the ribs that stop it that way (with the moment of its offset centre of mass), and the
floor's equal and opposite reaction on that face of the exterior. The floor
is hard and flat (`distribution: "flat"`): the ribs of step 6 solve for
where it pushes, which is where the shell is stiff behind the face. `g` is
the design deceleration you choose (a few hundred for a hard-floor drop of
a small rigid product; `loadpath feel` designs drop cushioning when the
interior should soften the fall). The shell lands too. Before there is one it counts at its bare
skin; each half is then read with what it came out at, ribs, mounts and lip, and so are the
joints and lip that hold it (`seam` in checks.json). `squeeze` presses two patches of the
exterior together across an axis; `press` pushes a patch with the far face
held. Load cases, a `switch` block (a push pad; see SWITCH.md, the
plunger and its seat read off the placed parts) and a `feel` block pass
through. Component `watts` go into the study's `thermal` block when the
brief has one.

`rattle: {band, maxAmplification, g, maxTravel}` holds every mounted part
still in the hand: each massed part gets a feel `isolate` target
(FEEL.md) from the skin where the hand is (`hold`, default the whole skin)
to its cradle, with its resonance kept above the handling `band` (default
150 Hz, at most 1.25x the hand's motion over it) and a knock at `g`
(default 5) moving it under `maxTravel` mm (default 0.1) on its mount, so
it neither rings nor knocks against its neighbours. The targets are
designed with everything else and read on the delivered part, modes
included.

`connector: {component, type}` (one, or a list) is what a user does to a
port: a plug pushed home, pulled out, and levered sideways while it still
works, through the mount of the board the socket sits on (`component` is
the socket, `installedOn` its board), with the moment of the lever arm, and
the hand holding the face across from the port. `type` picks the spec
numbers (connectors.py): `usb-c` is 20 N in, 20 N out (the top of the
spec's 5-20 N and 8-20 N ranges, the stiffest new socket), and 8 N across
the plug's thin side and 20 N across its wide side, 15 mm out from the
socket's front edge (the 4-axis continuity test); `usb-a` and
`usb-micro-b` are there too, and `hdmi-a`, `hdmi-c`, `hdmi-d`, `audio-3.5`, `barrel`, `microsd` and `rj45`, each from a maker's own
specification: of those only `hdmi-d` has a side force. Any number overrides (`insert`, `withdraw`,
`side {thin, wide}`, `lever`). `abuse: true` adds the wrenching moments at
which the plug itself may break (USB-C 2.0 N·m and 3.5 N·m), held to a
safety factor of 1 of their own (the product only has to outlast the
plug); several times the side load, so off by default. The board's mount may move at most
`maxShift` mm in those cases (a goal clearance): by default the plug's gap
to the edge of its opening, since a board that moves takes its socket along
and flexes no solder joint. The cases are named
`<component>-insert`, `-withdraw`, `-side-thin`, `-side-wide`.

With a split, the socket's keep-out is marked as a connector, and the cut and the faces that hold the socket are chosen from these forces ([CAPTURE.md](CAPTURE.md)); `retention` gives the socket's legs' datasheet rating.

`connectors.connector_cases` writes the same cases for any study, with a
load target where the board bears on the part.

**5. It writes an ordinary study**: the exterior as its `skin` (preserved,
never edited, with no skin across the openings; where the exterior draws
the port inside an opening, a USB-C stadium in a box drawn round it, only
the port's own section is cut, so its rounded wall stays), the whole interior as
design space, components as keep-outs with their paths, cradles as
preserves, and no supports (`inertiaRelief: {"balanced": true}`): a drop and
a squeeze balance themselves, and what any other case leaves over, a cable's
twist say, is put on the whole skin, as a hand or the product's own weight
takes it: `heldByHand` in the report. Where the brief gives `supports` they
hold it, a cover that sits on the base's rim is held there, and a study with
more than plain loads (a `feel` block, heat) on a small patch of the rest face.
With `fixed` parts the supports and mounts are checked against them,
because that is what `verify` reads: a rest face with a window in its
middle stands on three points of the fixed part round it instead, and a
cradle that overlaps no fixed material hands its mass to the nearest
mount that does. A part with no room for a cradle (every side is in
another part's way in) has its mass carried by the mounted part it rests
on; `installedOn` says the same thing explicitly.
`out/cad/` has every placed part as an STL in product coordinates and
`out/enclosure.json` says how each value was found.

**6. With `--run` it designs and checks it.** A shell under plain forces
becomes one even wall with a web under each mount and ribs only where the
loads ask for them (`skinribs.py`): first the plain design an engineer
starts from (one wall, one grid of ribs of one height), then ribs whose
height follows the load, and the lighter one that holds is kept. The wall
is never thinner than the process makes, rib width, draft and root fillets
follow the process too, and every solid is read on tetrahedra before it
counts. With a `cooling` block, every temperature is then read on that
finished wall against its limit. Where the wall runs too hot or cannot hold
the loads, or the study has a `switch`, `feel` or `thermal` block or says
`structure: "search"`, the interior is designed freely instead, and the
output says why
([a desk hub with a 0.4 W board, both ways](images/interiors/warm-hub-wall.png)).
Then
`out/checks.json` reads the delivered part the way the designer and the
engineer would:

- **the exterior untouched**: points sampled on the delivered surface,
  each one's exact distance to the exterior mesh (nothing proud of it),
  and points sampled on the exterior, each one's distance to the delivered
  surface (all of it still there, openings aside);
- **every load case on the delivered part**: `verify` on cut cells (or
  tets where installed), not the optimizer's grid, with the safety factor
  per case and no part's keep-out or path intruded on;
- **every part clear**: the delivered mesh against each component's own
  solid, on every design (switch and feel designs too, which have no load
  cases), by how deep it reaches in, not how much volume (below).

## Parts are solids

A component's keep-out is its body (`"body": true`, set on every
component by `enclosure`, `handoff` and the split shells, and on the
mating lip each cover closes over): the solid the part fills where it
sits, before its way in is swept from it. Two solids cannot share space,
so nothing printed may be inside it, whether the optimizer put it there
or something drew it. That second case was the leak. The optimizer's
grid already leaves out every cell a keep-out touches, and the mesh is cut
by the keep-outs exactly, but what is drawn (preserved) was exempt from
both and from the check: the cradles, read by rays every 0.5 mm under a
part, rose up to 0.5 mm into boards and motors at their edges, and a split
shell's lip ran 1.2 mm through the remote's LED and 1.5 mm through the
tool grip's motor. A check by volume (1 mm^3) also passed a film 0.6 mm
into a board's edge, because it was thin.

So a body:

- cuts every preserve but the skin when the study is read (a cradle seats
  on the part's own surface, a lip is notched round it), and the
  optimizer, the mesh and the checks all see the cut shapes;
- is cut from the finished mesh last of all, after the pinch balls and
  welds, so nothing that comes after the exact cuts can put material back;
- is checked on the delivered mesh by depth (`bodyIntrusion`: per body
  the volume, the deepest point and where it is, and which drawn shape it
  is in), failing past 0.05 mm, the exterior check's tolerance;
- reports what it cut from the drawn shapes (`bodyIntrusion.drawnCut`,
  with depths), because a drawn shape standing in a part is a mistake in
  whatever drew it, and the designer or agent should see it.

The skin is never cut: the exterior is the designer's, and a part through
it fails the check instead.

## How good is the inside?

Strength and an untouched exterior do not make a good interior. `--run` holds
the product to the interior standard, and is not `ok` until it passes: every
part held six ways, room for tolerances, ports lined up, the way in on the
delivered part, what keeps it shut, no solid lumps or needless plastic, room
for the wires, a battery that can be changed, with a section picture through
each component ([INTERIOR.md](INTERIOR.md)). The puck below fails it, for reasons the
sections show.

## Parts that only go in at a tilt

Some layouts fit and still cannot be put together by sliding. The
commonest: a board longer than the opening it goes through, with a
connector that has to end up out through a port in the end wall. No
sequence of straight slides gets it there, and a search that only slides
rejects the layout, though anyone assembling it does the obvious thing:
nose into the port at a tilt, then lay the board flat. Rejecting that
layout costs a real product a longer door, a split it did not need, or a
smaller board.

So the way in is a rigid-body motion, turns included (`motion.py`,
`placement.insertion_motion`):

- **Positions and tilts together.** The straight search tests every
  position of the part as it sits. The tilt search makes the same test
  for the part tilted about each axis through its middle, a step at a
  time (a step moves the part's far end about one grid cell), so each
  tilt is a layer of free positions. Within a layer the part slides;
  between neighbouring layers it turns a step where it is. The layers'
  connected regions are searched breadth first from where the part sits,
  the three axes taking turns, so the way out found needs the least tilt.
- **Only as much as it needs.** A layer costs one FFT and is computed
  only when the search reaches it. A part with a straight way in never
  gets here; a part that cannot begin to turn costs three layers per
  axis. The desk hub below takes about 4 s for its final path.
- **With room first.** The first search grows the part by 0.3 mm and half
  a cell, so the route has room to spare and its keep-out cuts nothing
  from the skin. If nothing that comfortable exists it is searched again
  closer, down to the path tolerance.
- **A few moves, each checked exactly.** A route off a grid is a staircase
  of cells and tilt steps. It is reduced to the fewest slides and pivots
  that are each clear when walked at the part's surface points: between
  any two poses with different tilts there is one line that stays put,
  and the move is a turn about it. A part with no way in is still
  reported with what it hits.

The path is written into the keep-out as legs, as the part leaves:

```json
"insertFrom": [{"turn": 10.5, "about": "+y", "at": [-33.2, 0.0, -38.0]},
               {"toward": [0.966, 0.0, -0.258], "length": 10.9},
               "-z"]
```

A turn sweeps the keep-out through the arc, so nothing generated stands
where the part swings. And the same legs, turned round, are the steps in
`enclosure.json`:

```
1. Hold board (with connector on it) tilted 10.5° about +y from how it
   sits (its +x end 5.2 mm toward -z), outside the -z side.
2. Bring it in toward +z.
3. Slide it 10.9 mm toward -x, leaning 14.9° toward +z.
4. Turn it 10.5° about a line along y through x = -33.2, z = -38, its +x
   end 5.2 mm toward +z, until it sits square: it is home.
5. Fit foot from outside.
```

This is the layer between two kinds of tool. A code that optimizes
material stops at a density field and has no idea a board must get in. A
scripted or generated CAD model has the board and the door and no idea
whether one passes the other. Here the layout, the motion that assembles
it, the space that motion needs and the structure round it are one
answer, and the motion is handed back in words.

Limits: one tilt axis per path (no compound turns), 45 degrees unless the
brief says more, and the parts of a split shell still go in by straight
slides with the cover off.

## Split shells, cooling, any exterior

A closed exterior with no openings is assembled with its cover off: give
the brief a `split` block and the study is handed to `shells.py`, which
picks or takes the parting line, finds the paths into the base, and adds
the lips, bosses and snaps (one study per half). A `cooling` block
(components' `watts` and `maxTemp`, skin touch-temperature limits, vent
sizing) passes through to `cooling.py`. The exterior can be any mesh,
STEP, a generated mesh that needs repair, or an SDF: `handoff`'s intake
(`exterior.py`) cleans it first.

For two milled cups, give `"material": "6061-t6", "process": "milling", "split": {"normal": "z"}`.
The split search uses flat axis planes. Each half takes one 3-axis setup through its open face
(`+z` on the base, `-z` on the cover in this example). Use the two half studies for design.
Inside corners get the radius of the smallest cutter, 2.5 mm across unless you name another:
`"process": {"type": "milling", "toolDiameter": 2}`. [INTERIOR.md](INTERIOR.md) says what of a half no cutter makes.

## The example

`examples/enclosure/sensor_puck.py` writes a generic handheld sensor puck
(a 67 x 56 x 24 mm pebble with a USB-C port at one end), its parts and its
brief, then runs it. `examples/enclosure/render.py` draws the result.

![sensor puck: the parts as placed, the delivered base and cover](images/enclosure/sensor-puck.png)

Nothing about where the parts go is in the brief beyond the rules, and
nothing about how they are held. The run took 16 minutes on four cores
(2026-12-31):

- **The board and its USB-C connector** sit on the port's axis. The base
  stops the board each way and takes the plug's push, two posts in the
  cover press it down.
- **The battery** lies under the board on tape, on a floor raised to the
  336 mm² that the tape needs to hold it in a drop. Nothing hard
  presses on the cell.
- **The motor** is stuck into a ring in the cover, so its wires stay short.
- **The halves** close on four hooks and a lip. A drop pulls at most 13.6 N
  on one hook, which breaks at 42.7 N.
- `assembly.steps` is the order a person follows: tape, battery, board, motor,
  then the cover until its hooks click. The hooks have square backs, so this
  one does not open again; slope them or use screws where it must.

Each half is also written as a STEP solid beside its STL (`halfstep.py`; not by `--quick`). Its flat walls,
ribs, mounts and openings are planes and its bores and straight rounds cylinders, at the sizes they were drawn at. Rounded corners are
spheres, a turned outside is one surface, and a straight rib's top and feet are one smooth face at the profile the rib was drawn at.
No corner of the STL is farther than 0.03 mm from it; between corners a curved face stands over the STL's own facets by as much as
they cut inside the curve (`ownFacets`, at most 0.1 mm at a rib's top). Where ribs cross or end on a mount, what the optimizer grew,
and an outside that curves freely are still facets. `checks.json` says how many under `parts.<half>.step`, or why no file was written.

A ribbed half with a box-like outside is then built again as a CAD solid from its drawing: walls, mounts and smooth blends, with no facets
(`halfcad.py`). That file takes the other's place (`"from": "construction"`) when it is a valid solid, stays within the process's own
accuracy of the STL (0.3 mm for sintered nylon; drawn faces within 0.03 mm), goes no deeper into any part's room, and has no more open,
creased or uneven joins. Otherwise the file above stays, and `construction.why` says what was off. The desk hub's cover is built this way:
its open and creased joins went from 3,074 to none, and so did its base's.

How smooth the two files have to be (`python -m loadpath.evals.bodies`, gate 3): every surface loadpath makes meets its neighbours in position,
tangent and curvature. A plain round that the designer drew on the exterior runs from arc to flat with a jump in curvature; it is kept as drawn,
told under the table, and fails nothing (decided by the project's owner, 2027-01-02). Whether an edge is such a one is read from the exterior
as it was given (`surfaceread.as_given`): the edge lies on it, and it bends there by the same amount on both sides. Nothing else is let
through. The inner wall's corners, an exact offset of those rounds, are loadpath's and still fail.
A gap or a break in tangent fails wherever it is, drawn or not.

`checks.json` reads the delivered halves, not the optimizer's grid:

| check | base | cover |
|---|---|---|
| mass | 10.3 g | 7.1 g |
| safety factor, worst case (goal 1.5) | 1.9 | 2.6 |
| exterior proud of the designer's surface | 0.0 mm | 0.0 mm |
| exterior surface still there | 100% | 100% |
| watertight STL | yes | yes |

The interior standard ([INTERIOR.md](INTERIOR.md)) passes 51 of 51 readings.
The strength is loadpath's own reading; no printed puck has been tested, and
the socket's own solder legs still take 8 N when a plug is levered upward,
because the cover has 0.4 mm of play there.

## Six more products

`loadpath/evals/products.py` writes six more generic products, each an
exterior, its parts in plain words and a brief, and the evals run each one
end to end (`python -m loadpath.evals.run enclosure-remote`, and so on):
placement, ways in, the split where there is one, the design (run, feel,
switch or cooling) and the checks on the delivered part. Two of the
exteriors are generated-style meshes (holes, a doubled patch, flipped
faces, debris) that the intake wraps first.

| product | made as | what it asks for |
|---|---|---|
| remote | PA12 SLS, top/bottom split | IR LED aimed out its window, cells over the battery door, 300 g drops, a 120 N squeeze, a 30 N thumb press |
| band pod | TPU 88A, one piece | board on the sensor window, a cell that can move 1.6 mm in a 1.2 m drop, a soft pinch |
| speaker | PETG FDM, generated mesh | driver up into the grille, USB-C in its port, a 1 W amp and an 18650 kept cool, the shell cool to hold |
| tool grip | PA12 MJF, generated mesh, clamshell | motor aimed out the nose, cell in the handle, a trigger where the finger falls, a 250 N grip |
| smart button | TPU over a rigid back | a tactile switch that fires between 150 and 400 gf from 5 points on the dome; the back carries the board, with the coin cell under it |
| desk hub | PA12 SLS, one piece | a board 5 mm longer than the service door, its connector out through a port: in only at a tilt; a 200 g drop, an 80 N squeeze |

What goes in them, in every product that `MAKERS` in `products.py` lists, is
parts that can be bought, at their makers' dimensions and with their screw
holes, each figure's source beside it. Three boards are drawn, because nothing sold
fits what the product is about: the remote's, the smart button's and the
desk hub's.

The coarse tier (1.0 to 1.5 mm cells, short design runs, 2026-11-08). **These
were run with boxes drawn where the parts go** (until 2027-01-01) and do not
compare with a run now:

| product | pass | checks | mass | notes |
|---|---|---|---|---|
| band pod | yes | 7/7 | 3.6 g | drop and pinch windows met on the delivered part |
| smart button | yes | 8/8 | 6.4 g | 5/5 presses in window, worst SF 2.0 |
| speaker | no | 8/9 | 344 g | SF 1.57. The delivered reads now agree (amp 57.1 / 58.8 C, shell 48.8 / 48.9 C at 1.05 / 0.75 mm): the shell is 0.8 C over its 48 C touch limit |
| remote | yes | 12/12 | 72.8 g | worst SF 1.72 (base, a drop onto the underside) |
| tool grip | no | 7/9 | 38.6 g base | base SF 0.74 in the coarse run's 10 minutes (was 0.21); the cover's own run check ran past the box's 15 GB, so it has no part this run (its earlier part read 5.56) |
| desk hub | yes | 9/9 | 19.5 g | the board goes in at 10.5 degrees in three moves; worst SF 1.54 on the delivered part (2026-11-10) |

With real parts, and with no failed reading of the interior allowed
(2027-01-02): band pod 3.8 g, 43 of 43 readings, the cell's drop at 1.16 of its
margin; smart button 5.6 g, 23 of 23; hub door (the desk hub with its service
door) 8.4 g, 40 of 40, worst SF 2.10.

In the 2026-11-08 run every product kept its exterior untouched (0.0 mm proud) and every
component placed with a clear way in. What fails is strength and heat on
the delivered part at coarse settings, which the full tier (finer cells,
longer runs) is for.

Running them found and fixed these:

- A tilted parting line writes its way out as a vector, and the study
  reader took a three-number vector for a path of three legs.
- Generated wraps of 300k faces ran out of memory in trimesh's ray and
  closest-point queries without embree: the wrap report reads inside and
  outside off the wrap's own grid, and the exterior check uses libigl or
  chunks.
- The way-in grid reached 84M cells on a 150 mm remote; it is capped.
- Sweeping a way in by copying the part 201 times took over 10 GB; the
  sweep is now exact per-triangle prisms.
- A half with no passing outcome reported nothing; the closest part is now
  checked, and fails with numbers.
- The support of a product with a hollow middle landed outside the part;
  it now goes at the interior's centre.
- A housing given as `fixed`, with a 30 mm window in its floor for a heat
  plate, stopped `verify` twice: "supports[0] touches no material" (the
  support sat in the window) and then the same for the engine's cradle
  over it. Parts stacked on others (a board on a shield on a magnet ring)
  dropped their mass from the drop cases. Supports and mounts now land on
  the fixed part, and stacked parts' mass rides on what they rest on.
- The `cooling` block now takes each part's watts and limit from the
  parts list.

A second pass fixed what the first left open:

- **The check read stress the run leaves out.** The enclosure check left
  no band round loads and supports, so a drop's floor patch and a cradle's
  mass load read their edge stress, which grows without bound as the grid
  refines. The tool grip's cover read 0.09 there and 5.5 in run's own
  check of the same file. It now leaves out a design cell round them, as
  run and `loadpath verify` do; that alone takes the remote to 12/12.
- **A split half's loads from the other half.** A drop onto the cover's
  face pushed the base's components into its single 3 mm support. Loads
  on the other half now come in through the stretch of seam nearest them,
  and loads go to a half only where it has material under them half a
  cell deep (a press near a tilted seam once landed on a sliver of the
  base with no cell under it).
- **Drops spin the part.** A tool landing on its handle's foot with its
  motor out front: the floor's push and the parts' weight balance as
  forces but not as a moment, and the support carried the twist. Each
  drop now adds the spin the landing gives the parts (inertia relief on
  the components), so the case balances and the support carries nothing.
  The tool grip's base went from 0.21 to 0.74.
- **Heat reads that agree across grids.** Two components 0.4 mm apart
  conducted at their own 20 W/(m K) across the air between them on some
  grids; a component was read at nodes in the gap beside another; and a
  gap under a cell wide between a component and its pad read as air on
  some grids and contact on others. All three are fixed (docs/COOLING.md).
- **Each half of a split runs in its own process**, so the cover's run
  does not start with the base's memory still held.

Still open: the tool grip's base needs a longer run than the coarse tier's
10 minutes, and its cover's run check needs more memory than this box has
alongside everything else; the speaker's shell is 0.8 C warm; and the
split search once chose a 15° cut across the remote's top face with no room
for a snap (the remote asks for a flat split).