# A real board in: KiCad

An agent can now design a circuit board end to end. What it cannot do is
decide what holds the board: where it sits in the product, how it gets in,
what it is screwed to, what a USB plug does to it every day, and where its
heat goes. Topology optimization codes stop at a density field and know
nothing of boards; script and AI CAD draw a box round the board and know
nothing of loads. loadpath is the layer between, and this page is the
door in from the electronics side: **Claude can design the board;
loadpath designs the part it lives in.**

A board is not a box. Its outline is whatever was cut, it is as thick as
its stackup, its parts stand up from both faces to their own heights, it
is held by screws through its mounting holes, its connectors face out over
particular edges and get pushed on, and some of its parts make heat. All
of that is already in the `.kicad_pcb` (and the 3D models it points to),
so none of it is typed in again or guessed:

```
python -m loadpath kicad board.kicad_pcb --out board/ [--models DIR] [--power U3=0.6]
```

writes `board.json` (everything read, and where each number came from),
the board with its parts as one STL, `components.json` (what an enclosure
brief takes) and `stack-board.json` (what a stack takes). Usually there is
no separate step: name the file where the board goes.

In an enclosure brief ([ENCLOSURE.md](ENCLOSURE.md)) the board is a
component:

```json
{"id": "board", "rotate": "z", "margin": 0.3,
 "kicad": {"file": "board.kicad_pcb",
           "connectors": {"J1": {"opening": "usb-port"}},
           "power": {"U3": 0.6}, "maxTemp": {"U3": 85}}}
```

and in a stack brief ([WIRES.md](WIRES.md), `loadpath stack`) a board is
`{"id": "fc", "kicad": "fc.kicad_pcb"}`. MCP: `loadpath_kicad` reads a
board and returns the same summary.

## What is read, and from where

Every part in `board.json` says where its height, mass and heat came from
(`heightFrom`, `massFrom`, `wattsFrom`), so an agent can see which numbers
are the board's and which are estimates.

| | from |
|---|---|
| outline | Edge.Cuts lines, arcs, circles, rectangles and polygons (on the board or inside footprints), chained into loops; the largest is the board, loops inside it are cut-outs |
| thickness | the stackup's copper and dielectric layers, else `general.thickness` |
| board mass | FR-4 (1850 kg/m³) for the dielectric, copper (8960 kg/m³) at `copperFill` of each layer (default 0.5) |
| board conductivity | copper (390 W/(m K)) and FR-4 (0.8) in parallel by thickness: the in-plane value a cooling block spreads heat with |
| part body | its 3D model when the file is found (STEP with the `step` extra, or VRML), placed exactly as KiCad's 3D viewer places it, its solids as modelled (each open sheet its own hull), less what is through the board; else its fab outline (else courtyard, else pads) stood up to its height |
| part height | the brief's `heights`, else a `Height` field on the footprint, else the 3D model, else the package's standard maximum seated height read off its library name (JEDEC SOIC, SSOP, TSSOP, MSOP, QFN, QFP, PLCC, DIP, SOT, TO outlines; MLCC and chip-resistor thicknesses by size; axial bodies by diameter; 2.54 mm headers; USB-C, micro-B, USB-A, JST SH/PH/XH; ESP32 modules; a size in millimetres or an EIA tantalum code the name ends in; `kicad._HEIGHTS` lists each with its source), else `defaultHeight` (3 mm, and 8.5 mm for a part on pins or a socket), listed in `heightsWanted` by maker, part number and size, and asked for. `heights` takes a number, or `[x, y, height]` for a whole body whose footprint draws only its pads |
| not fitted | a footprint marked "do not populate" has no body; `notFitted` lists it |
| what stands on a header | a second 3D model in the header's footprint, 3 mm or more above the first, is another board: `carries` names it. Its size is not in the file |
| leads | `leadProtrusion` (one number, or by reference), else a header's, JST's or switch's own pin length less the board (at least 1.5 mm), else 2.5 mm, the most IPC-A-610 lets a trimmed lead stand; a plated hole under 0.5 mm is a via |
| part mass | a `Mass` field (g), else body volume at its family's effective density (moulded ICs 2.0 g/cm³, MLCCs 5.5, resistors 3.5, electrolytics 1.25, connectors 1.2): estimates, labelled so |
| mounting holes | MountingHole footprints (and a lone large drill on an H reference): centre, drill, copper pad, screw size (from the name, else the largest ISO size through the drill) |
| connectors | Connector and TerminalBlock footprints and J/P references; which way each faces (below); an outside socket (USB-C, micro-B, mini-B, A, B, HDMI, 3.5 mm audio, barrel, microSD) is typed by its name or value |
| heat | a `Power` field (W or mW; also `Pd`, `Dissipation`, `Watts`) and `MaxTemp`, or the brief's `power` and `maxTemp` maps. A board file carries no power numbers, so none are assumed: `heatSources` names the regulators, converters, chargers, amplifiers, radios, drivers and power switches (1 A or more) by their description, part number or package, each with the sum that gives its watts, and a warning asks for them by reference. Give 0 for one that runs cold |

Model files are looked for where KiCad looks (`${KICAD*_3DMODEL_DIR}`,
`${KIPRJMOD}`), in `models` folders given, and in a KiCad install's own
library (macOS, Linux, Windows); `.wrl` and `.step` stand in for each
other, since KiCad's library ships both. Checked against KiCad's own
library: the GCT USB4085 receptacle's STEP model lands on its footprint's
fab outline to 0.01 mm and stands 3.45 mm off the board.

**Which way a connector faces.** One whose name says it mates from above
(vertical, a plain pin header or socket, U.FL, JST's B and BM numbers)
faces off its face. One that stands out over a board edge faces out along
that edge's normal. Any other side-entry socket opens square to its row of
contacts, on the side of its hold-down pads, or else of most of its body:
a battery's socket 2 mm inside an edge opens to the battery, not through
the wall. Where the contacts say nothing, an edge within `edgeReach`
(2 mm) decides, and what is left is flagged as a guess
(`connectors.J4.out` settles it). The mouth is the body's outermost point
that way, at mid height. `kicad.ports(board, refs, frame)` gives the
mouths in the frame the product is drawn in, as a component's `ports`, so
a wire's end is never copied by hand.

## What it becomes in an enclosure

- **The board**, as one component: the outline less its cut-outs and
  holes, with every part that stays on it, at the mass of the laminate
  plus those parts and the in-plane conductivity above.
- **Each connector and each part that makes heat** (and any in
  `separate`) as its own component `installedOn` the board, in the
  board's frame: so a connector can be aligned to an opening (`alignTo`,
  from `connectors.<ref>.opening`) and a cable can leave from it (`ports`:
  `mate` at the mouth, the way it faces), and heat sits where the part is.
- **Screws, not a cradle.** A board with mounting holes is held on them
  (`mount.type: holes`): under each hole a threaded sleeve the board's
  pad bears on (tap drill 0.84 d, wall max(1.5 mm, 0.35 d), 2 d of
  thread, the same rules as `fasteners`), and kept clear of material the
  screw's shank through the board, its head (ISO 4762, d high) and the
  driver's line from the head to the skin. The sleeves go on the board's
  underside unless the brief's `side` is nearer its top or something
  below is in the way (another part, or its way in); a board with no
  holes falls back to a cradle. The optimizer grows what carries the
  sleeves to the skin: the drop cases put the board's mass (laminate,
  parts, connectors) through them, as a real board's inertia goes.
- **Plug loads.** A connector connectors.py has forces for (USB-C, USB-A, micro-B, HDMI, 3.5 mm audio, barrel, microSD) aligned to an opening
  gets its plug cases (connectors.py: 20 N in, 20 N out, 8 N and 20 N
  sideways at 15 mm for USB-C), through the screws' sleeves, with the
  board's travel capped so the solder joints are not flexed.
  `plugLoads: false` turns them off; any number overrides.

## What it becomes in a stack

`size` (the outline's bounding box and the stackup thickness), `mass`,
`watts`, `maxTemp` (the lowest any part allows: one temperature per board
is what the stack model has), `above` and `below` (the tallest part or
lead on each face) and `ports` (each connector's mouth and facing, in the
board's frame), with `standoffs.count` from the mounting holes when the
brief does not say. Anything the entry says itself wins.

## A parts list beside the board

Most open designs publish the board file and a parts list. `loadpath.devboards.on_board(lines, "x.kicad_pcb")` says which lines are
soldered to that board, by reference and nothing else, so they are not placed a second time, and returns the rest. Where the board file
has no height, mass or socket for a part, the line's is taken and named with its source; what the board says itself is not overruled.
References on one side only are reported, and so is a line that cannot be the footprint its reference names (0402 against 0805, HDMI
against USB-C, a fan on U2): nothing is taken from it.

A development board has no board file to give, only a name. `loadpath.devboards.find(line)` knows 53 (`loadpath/data/devboards.json`):

- Adafruit: QT Py, Feather, ItsyBitsy and KB2040, 19 of them;
- Arduino: UNO R3, R4 Minima and R4 WiFi, Nano, Nano 33 BLE Rev2, Nano Matter, Nano ESP32 and R4;
- Raspberry Pi: 3B+, 4B, 5, Zero, Zero W, Zero 2 W, and the four Picos;
- Seeed XIAO: ESP32S3, ESP32C3, ESP32C6, nRF52840, RP2040, RP2350;
- SparkFun Pro Micro: RP2040, RP2350, ESP32-C3; Teensy 4.0 and 4.1; LOLIN S2 Mini; NanoPi NEO Air;
- Espressif: ESP32-DevKitC V4 (WROOM-32), ESP32-S3-DevKitC-1, ESP32-C3-DevKitM-1.

Each is measured on its maker's own CAD, board file or drawing, which the record names. A name that is nearly one ("XIAO ESP32S3 Sense"), covers several
("Arduino Uno", "Teensy") or is used by several makers ("Pro Micro") comes back as a question.

Pin headers decide the box round a small board, so they are the board's own: `headers` is fitted, none or sockets, and `header height` how far they stand off it.
"with headers", "without headers", "Zero WH" and "10.5 mm headers" on the line are read; so is a maker's number that says it (ABX00071 without, ABX00072 with). `watts` and
`maxTemp` are there where the maker prints them: every Raspberry Pi but the Picos has its typical bare-board current.

`python tools/devboards_from_cad.py --steps DIR --check` measures the records against the makers' files again.

## A worked board

`tests/data/kicad/sensor-board.kicad_pcb` is a 40 x 28 mm board made of
KiCad library footprints: four M2.5 holes, a USB-C receptacle over the -y
edge, a QFN with `Power 350mW` and `MaxTemp 85` fields, an SOT-223
regulator, 0805 capacitors (one on the back), an electrolytic with a 3D
model, a JST SH lead on the +y edge and a 2.54 mm header. Read: 1.58 mm
stackup, 3.4 g of laminate and 4.7 g with its parts, every height from a
package rule or the model (none assumed), the USB-C facing -y with its
mouth 2.51 mm past the edge, the JST facing +y, the header up.

Put in a 56 x 42 x 22 mm box with a USB-C slot in the -y end and a lid
on top (`tests/test_kicad.py`), the board is placed with the receptacle
0.31 mm short of the outside (brief: 0.3), goes in from the top and slides
into the port, and is held on four M2.5 sleeves under its holes,
with the drop and the four USB-C plug cases going through them.

## Against makers' own boards

`python -m loadpath.evals.boards OUT [--pictures]` reads three openly
licensed boards from the `.kicad_pcb` alone, with no 3D model of a part,
and compares them with the STEP of the populated board their makers
publish (issue #264; files pinned in `evals/truth/manifest.json`). In mm,
2027-01-01, before the work in brackets:

| | room multisensor | Silkscreen e-paper reader | Watchy v1.0 |
|---|---|---|---|
| outline off by, at most | 0.08 | 0.09 | 0.07 |
| mounting holes found | 4 of 4 | 6 of 6 | none there, none read |
| parts compared | 94 | 169 | 55 |
| height, median error | 0.05 (0.05) | 0.05 (0.10) | 0.10 (1.81) |
| parts read SHORT by over 0.1, and the worst | 1 (7), 11.7 | 1 (14), 0.35 | 0 (2) |
| short and not asked for | 0 (1) | 0 (0) | 0 (1) |
| read tall by over 0.5, and the worst | 12 (16), 3.9 | 16 (13), 4.1 | 7 (37), 1.8 |
| heights assumed | 12 (21) | 15 (27) | 8 (39) |
| leads on the far side read short | 0 (3) | 0 (2) | 0 (0) |
| connectors' type wrong, way out wrong | 0, 0 (0, 0) | 0, 0 (0, 3) | 0, 0 (0, 1) |
| mouth off by, at most | 3.9 (3.6), a socket's assumed height | 1.8 (7.4) | 1.4 (6.1) |
| parts that make heat, named | 5 of 5 (0) | 4 of 4 (0) | 3 of 3 (0) |
| of those, watts on the board | 0 | 0 | 0 |

Some of `_HEIGHTS` was measured on these same boards, so the table
flatters it. With every such entry taken out, 2, 1 and 1 parts read short,
all of them asked for, and 16, 17 and 11 heights are assumed. A fourth
board that nobody here has looked at is still to be found.

What a board file cannot know, and is asked for: the height of a maker's
own part (the multisensor's motion sensor stands 20.2 mm; its footprint
draws two pads), a module that plugs onto a header (its three radar
boards reach 9.3 to 9.7 mm), a part whose body lies beside its pads
(Watchy's motor, 12 mm outside them), leads drawn uncut (3.8 mm), a
laminate ordered thinner than the file says (Watchy's file says 1.6 mm,
its STEP 1.0), and every watt.

The multisensor's interior case takes its board file for where the air
sensor's cable plugs in. In the case's frame the file's USB-C mouth is
0.01 mm from the STEP's socket and its motion sensor 0.004 mm from the
hole's axis. The board's body there is still the STEP's.

## What the case would like of the board

```
python -m loadpath board-advice brief.json [--board ID] [--fixed J1,U3] --out out/
```

An enclosure takes its board as given. This says what a change of the
board would gain it, as a short list with numbers and a picture, and what
the case could change instead. **It only suggests: the board file is
never written, not even a copy.** Each change is made to the board in
memory and the board placed again with the same openings, clearances,
ways in and cables `loadpath enclosure` uses, so a gain in the list was
had, not estimated (`predicted` is the first reading, `measured` the
layout's). One that does not deliver is left out.

| what limits the case | the move | the gain given |
|---|---|---|
| a socket beside its opening, or on another edge | onto the opening's middle | the board fits; mm it was off |
| a socket further behind its opening than asked | out over its edge by that much | mm of reach for the plug |
| a part too tall for where it stands | the nearest place on either face with the room | the board fits; mm and cm³ the form would otherwise grow, tried too |
| one part that alone sets the size of a form that fits | the same | mm and cm³ the form comes in, tried in the shorter form |
| a cable's socket on the far side from its lead | a free edge nearer the lead's other end | mm of cable and its tightest bend |
| a screw hole with no room for its sleeve or head | the nearest place that has it | the screw can be used |

With each: what stands in the way on the board at the new place, as the
file shows it (parts, screw holes, keep-outs, tracks and vias, pads to
connect again). Left alone: a part that stands in an opening, heights
shared by several parts, a gain under the process's own error on both
walls, a shorter cable under the 12 mm a hand needs, and anything in
`--fixed` or locked in KiCad. **A part whose size is only assumed is a
question, not a suggestion** ("it does if it stands no more than ... mm").
Moves are in the board's frame (x right, y up, seen from above).

On two makers' boards (`python -m loadpath.evals.advice OUT`, 2027-01-01,
issue #267; simulated, nothing printed):

| | as it is | with a flaw, which came first |
|---|---|---|
| ESPHome room multisensor, in its maker's housing | fits, nothing suggested (1 layout, 67 s) | USB opening 5.0 mm to one side: the maker locked that socket in KiCad, so it stays and the opening is asked to move, 5.0 mm (4 layouts, 101 s) |
| Silkscreen e-paper reader, in a box drawn to its maker's table | fits, nothing suggested, and one question: how large the card socket is (1 layout, 14 s) | USB opening 5.0 mm down: the socket 4.9 mm down, or the opening back (37 s). Back wall 1.5 mm too close over a 4.0 mm coil: that coil, 1.2 mm short (0.3 was to spare), to free board 10 mm off (32 s) |

And one nobody planted: the reader's maker gives the USB-C opening in a
table of enclosure dimensions, centred on y 103.975. Its board file and its
STEP both have the socket on y 106.95. In a box drawn to the table the
answer is "move J1 3.1 mm, or the opening 3.1 mm the other way".

The flaws are in the case; no maker's board was changed. On the library's
own board (`tests/test_boardadvice.py`): a socket 6.0 mm along its edge
comes back 6.0; one on another edge is turned to its opening; one set 3 mm
in comes out the 1.7 its plug lacks; an 8.5 mm header under a low roof
goes to free board; a lead's socket goes to the cell's side (51 mm of way
to 23); an 11 mm header that alone sets the roof goes to the other face and
the form comes in 3.2 mm of the 3.3 read; a screw hole moves 0.5 mm clear of a part in its sleeve.

What it cannot know is why a part is where it is: a regulator by its coil,
an antenna's clear edge no keep-out draws, a sensor away from heat. Say so
with `--fixed`. It moves one thing at a time, lays no track, and says a
form can come in only where a straight length can be taken out of it.

## Trace routing, by KiCad's own check

![Watchy v3: the router before, now, and the maker's own](images/boards/watchy-routing.png)

`pcbroute.route_grid` lays tracks on a placed board and `pcbroute.drc` has
KiCad judge them, under the rules of the project file beside the board:
`violations` by type, and `openNets`, how many connections each net lacks,
the ground's too. KiCad 8 and later by `kicad-cli pcb drc`; KiCad 7 (what
Ubuntu 24.04 has) by its Python, which writes the same check's report.

`python3 -m loadpath.evals.routing OUT` (issue #268, 2027-01-02, KiCad
7.0.11) takes the tracks off three versions of one watch board, Watchy
(MIT), routes the copies, and holds them to the maker's own routing:

| | connections | the maker's: open, too close | before: open, too close, too thin | now |
|---|---|---|---|---|
| Watchy v3, 4 layers, 3 with tracks | 192 | 0, 9 | 48, 31, 8 | 5, 9, 0 |
| Watchy v1.0, 2 layers | 114 | 1, 18 | 47, 50, 16 | 20, 15, 0 |
| Watchy v2.0, 2 layers | 125 | 1, 18 | 53, 42, 19 | 26, 15, 0 |

"Too close" is KiCad's `clearance`; what the maker's board has is its own
(an antenna drawn over its feed), so that count is the bar. Before, the
router named 3 nets open on v3 where KiCad found 7, the ground among them.
Now the two lists are the same there. On the two-layer boards KiCad still
finds 4 and 5 gaps in the ground that the router does not name: its tracks
cut the poured ground into pieces, and nothing stitches them yet. That was 2
and 3 before, with fewer tracks laid.

**No board comes out finished.** The maker closed every net and ours did not,
so treat what it gives as a start to finish by hand. The maker's power tracks
are wide and its chip's ground pad has ten vias; ours are as narrow as the
narrowest piece the maker used on that net, with one via. One design in three
versions; no pair, impedance or heat was read; nothing was built. It takes
about 2 to 3 minutes a board where it took under one. Starting over with the nets that
failed first (6 and 7 tries) and priced overlaps (`NEGOTIATE=8`) both left
more open than the first try.

## Limits

- The body of a part with a model is its model's solids, not the hull of
  the whole model (a USB-C socket's hull took in its tabs and legs, and
  its keep-out and way in came out a squared block). A solid the model
  leaves open (a sheet, not a closed shell) stands as its own convex hull,
  so the notches inside one such sheet are still kept clear. A mid-mount
  socket's shell below the board, in its slot or past the edge, is kept.
- No power is guessed. Heat is only what a field or the brief says; what
  makes heat is named, not measured.
- No U.FL or Qwiic socket is on the three boards: that they open upwards
  (U.FL) or by their contacts (JST SH) is tested on drawn footprints only.
- A through-hole part's leads stand as one block under all its pins, so a
  three-legged sensor keeps clear the triangle between them too.
- Part masses without a `Mass` field are envelope estimates; on most
  boards the battery and the laminate dominate a drop case anyway.
- Hole sleeves assume thread-forming screws into the print (or an
  insert: give `threadLength`); standoffs and nuts are not drawn.
- KiCad 6 to 10 files; KiCad 5's `module` and `fp_text` forms are read,
  but its 3D model offsets in inches are the only unit difference handled.
