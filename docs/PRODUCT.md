# A form and a parts list in, a design out

A person has the outside of a product and a list of what goes in it. `loadpath product` turns the two into an ordinary brief for
[`loadpath enclosure`](ENCLOSURE.md), and says first what it had to assume and what it does not know.

```
python -m loadpath product form.stl parts.csv --use hand --material pa12 --process sls --out out/
```

The form is the outside alone, a closed mesh or STEP, with its openings cut in it. The list is what the person has: CSV, TSV, a Markdown
table, JSON, KiCad's BOM export. A line's part comes from its maker's figures, the board's own file, the CAD in a `File` column or
the size on the line. A board can be its `.kicad_pcb` or a STEP of it with its parts on: its ports are read from the file
([boardstep.py](../loadpath/boardstep.py)), so they are matched to the form's openings. Its screw holes, soldered nuts, heat, copper's conductivity and sockets come from the same
reading; a hole that takes no screw (a tooling hole by its footprint's name, one with a part in it or over it) is listed with the reason and never becomes a mount.

It prints a short list and writes the same to `out/product.json`:

- what each line became, or why it is not a part to place (a screw, a resistor on a board, tape);
- which opening each port shows in, and which ports have no hole. A hole is never cut unasked;
- **Assumed**: every figure nobody gave or published, with what it was taken from. Sources are shortened on screen and whole in `product.json`, where the
  assumptions that change nothing in the brief are too (the report gives their count);
- **Needed first**, last on the page: each missing thing as one question, with what is taken if you accept it unanswered (`else`).

If something needed is missing it stops there with exit code 2. Answer by name, or take an offer by name; there is no way to take all of
them unread:

```
python -m loadpath product form.stl parts.csv --use hand --out out/ --answer board.size=25.4x38.1x1.6 --accept board.mass
```

| question | answer | what is offered |
|---|---|---|
| `use` | table, wall, hand, pocket, worn | hand |
| `PART.size` | mm, and grams if known (`12x12x3, 1.5`), or `none` if it is not inside | leave it out |
| `PART.mass` | grams | its body at 2 g/cm³, kicad.py's estimate for a moulded package |
| `PART.MOUTH.opening` | a side and a place on it, `-y@0,3.2`, or `none` | where the board's other ports put it, else closed in |
| `BOARD.screws` | `yes` or `no`: screw it down through its own holes with screws the list does not have; not needed to go on | yes; without an answer it is held by its edge |
| `BOARD.watts` | W the whole board gives off; not needed to go on | nothing: no heat is checked |
| `BOARD.plugs` | `J7=20x15x5; J9=HLK-LD2450`: a size or a name for each socket something is plugged into, or `none` for all. One question for the whole board | none |
| `PART.lead` | `40, jst-gh-6, -x@0,3.2`: of its lead, how long, how it is joined, which side it leaves by; any of them, in any order; not needed to go on | nothing: the finished product's `wiring` stays undecided |
| `OPENING.shows` | a part and its side, `board:-y` or `board:top`, or `air`; `board:top@0.5` where it is known to stand 0.5 mm behind the outside, `@-0.5` out of it; asked once for each side of the form | air |
| `PART.SOCKET.at` | which opening a socket the line names is in, where two would take it; where one does, that one is taken and listed | none: no plug pushes there |

A figure nobody asked about can be told the same way: `mass` (g), `watts`, `maxTemp` (C), `growth`, `tolerance` and `margin` (mm), as `board.margin=0.1`.

With nothing needed missing, `out/product.brief.json` is a brief like any other: read it, change it, run it again. `--run` hands it to
`loadpath enclosure --run`. Over MCP the same is `loadpath_product`.

**What it does not ask.** Only what changes where a part goes, whether it holds or whether it reaches its opening. The rest is taken and listed under
the name it can still be answered by (`--answer filter.size=6x4x0.1`):

| taken | when |
|---|---|
| a sheet is not placed | it is thinner than the room left each side of a part anyway (interiorfits.py): a 0.1 mm dust filter against 0.2 mm |
| a mass, at 2 g/cm³ | even as solid steel a fall would push it with less than the 10 N its holder must stand anyway (mounts.py), and all masses taken so are together under 2% of the known whole (interiorlayout.py) |
| openings are the screws' | round, at least two, as many as the list has of one screw, between its clearance hole and the way for its head (fasteners.py) |
| what a board's holes are for (`BOARD.screws`) | screws of the holes' own size and enough for them, when the list does not say what they hold, are the board's. A row that is another part's, and that part on the board, leaves the holes to it: the room sensor's four M2 hold its speaker box |
| rows of slots are for air | nothing on the list works through them (a speaker, a microphone, a sensor, a fan); if something does, the question helps but holds nothing up |
| a line is no part to place | the list shows it: a second product with its own board and feet, a heading with a row number, a strap, rubber feet, a gasket with no size, a flexible circuit, a veneer |
| lines are soldered on a board (`list.soldered`) | only their name or the rest of the list puts them there: no reference, no footprint. All are one row with every name, those with a body of their own first. Answer with the ones that are parts of their own, `--answer list.soldered="Rocker Switch; Whip SMA Antenna"`, by name or row number; each is then looked up or asked about like any other. Any line read as soldered can be named |

A part that takes room and has no size is always asked about.

A reader of parts lists gets about 4 rows in 5 of a hand-written one it has not seen ([#274](https://github.com/connorwhite-online/loadpath/issues/274)), and its worst error is a part taken as soldered, because that part is then missing without a word.
Each of 26 published lists put to the reader as it was when it first met them had 34 such rows: the row above names 24 of them (`inferred` alone named 14), beside 41 that are soldered. The ten it misses have a reference or a footprint on
the list (`BT1`, `FS1`) or are a chip by name. With today's reader all 30 lists in tests/data/bom are sorted right; there the row costs 9 of them one line, with at most 10 names, where there were 19 lines.

**What is in a board's sockets** ([sockets.py](../loadpath/sockets.py)). A board file has its sockets empty. For each on the inside the name it has (its value, its line of the list, the
3D models its footprint shows) is looked for on the list and among the parts known here. A module with a maker's drawing is stood on it, contact on contact, the way round that puts its ground
on the board's ground; a speaker, a cell or a display lies where it has room, and the lead to it is a row of `ends` in `product.json` (which connector, where its mouth is, the part at the other end).
What was taken by name is listed under `board.J6` and can be answered there (`board.J6=none`). Two sockets on the same signals are for one of two modules: room is kept for either.
Left alone are programming headers, jumpers, antenna sockets and a bought board's pins. A STEP of a board says what connectors it has and not where they are, so there only the cables are asked about.

**Its leads** ([listwires.py](../loadpath/listwires.py)). Each row of `ends` with a part at the other end becomes a lead in the brief's `wires`, from the connector's place on the board; a display's flat
cable is its own (`joint`); a cell, a motor or a speaker that nothing else joins gets its two wires to the board. A cable line of the list that names the part is that lead, and gives its gauge and
length where it says them. A gauge nobody gives is the thickest the plug's contacts or the board's holes take, listed as assumed. Length, joint and where it leaves the part are asked (`PART.lead`)
and never made up. A lead is laid while the parts are placed only when both its ends are known; otherwise the plan says it was not laid.

## What it decides, and from what

| in the brief | from |
|---|---|
| wall (`skin`) | the thinnest the process makes (dfm_reference.py); `enclosure` thickens it where a load asks |
| how deep the form's holes are | the wall. A solid form's hole has a floor, and how deep it was drawn says only that it goes through; left deeper, the wall follows it in as a sleeve that stands in the board's way. The outside is as given (`exterior.stl` beside the brief) |
| a display and its window | a part said to show in an opening of its own size (0.5 mm free a side or less) lies level with the outside, with that opening's corners |
| loads | `loads.use` ([useloads.py](../loadpath/useloads.py)) and each plug's own standard ([connectors.py](../loadpath/connectors.py)). No squeeze or press is invented |
| which way a board goes in | its ports: of the 24 quarter turns, those that bring every port to its own opening. Two ports usually leave one, one port leaves two |
| where a part sits | its ports; with none, `enclosure`'s own rules |
| the split | searched by `enclosure`; in one plane for filament and milling, where a half stands on its rim |
| what fastens a part or closes the case | the list's own words: "taped", "adhesive back", "glued"; screws "through the back". Screws it says nothing of are left out, with a note |
| a cell's room to swell | its maker's figure. The 10% nobody gave is left to `enclosure`, which keeps the same and may give some of it up, saying so, before it refuses the cell |
| how a board is held | by screws through its own holes (`mount`, type `holes`, as deep a thread as the list's screws reach) only where the list has screws for them ([devboards.py](../loadpath/devboards.py), `screws_for`); else `enclosure`'s ribs |
| which side is down | assumed: the form's -z |

Every figure in the brief has a row under `sources` in `product.json`: `datasheet`, `standard`, `code` (read out of the part's name by a stated
rule), `given`, `cad` or `assumed` ([partrecord.py](../loadpath/partrecord.py)).

## How well it works

`python -m loadpath.evals.bom OUT [NAME ...] [--plan]` gives it five published products: the form, and the parts list their maker published or
the parts their maker's documents name ([evals/bom](../loadpath/evals/bom)). What comes out is held against the maker's own CAD. On 2026-12-31, before
this was written, nothing in loadpath read a list, so every column was zero:

| product | list lines sorted right | parts found | worst size error on an axis | openings given to the right part | questions that stop it |
|---|---|---|---|---|---|
| TinyWATCH S3 | 9 of 9 | 3 of 4 | 0.01 mm | 5 of 5 | 3 |
| room multisensor | 54 of 55 | 2 of 2 | 0.2 mm | 4 of 4 | 3 |
| Omi pendant | 84 of 88 | 4 of 6 | 1.7 mm | 0 of 2 | 5 |
| Ubo Pod | 6 of 8 | 3 of 3 | 8.6 mm | 10 of 10 | 4 |
| Near-DAP case | 5 of 5 | 1 of 1 | 7.3 mm | 6 of 6 | 3 |

The questions were 5, 5, 15, 10 and 5 until the same day (#248); the Ubo's three boards are one stack since #247. The parts and openings are counted after the questions are answered. From the form and the list alone it was 9 of 16 parts and 11 of 27 openings before the stacks.

Five more products that nobody had used here were kept apart and run once (#249, [heldout](../loadpath/evals/heldout/README.md)): 97 of 119 lines, 13 of 18 parts, 30 of 64
openings once answered, and no plan that placed every part. Those are the numbers to expect on a new product.

Each question was answered from the maker's documents where they do, else what was offered was accepted, and both are in `answers.json`; three sizes there (the
watch's display, the multisensor's air sensor, no maker's figure read) are the ones our own interior cases assume. Every figure in all five briefs had its source.
The multisensor was 14.5 mm short until its sockets had their modules on (#280), and the Near-DAP board 10.5 mm until its USB-C stood on it (#282). What is left is what a list
cannot hold: the Near-DAP board's documents give no height for its headers, and the Omi's motor is bigger in its CAD than on its own list. For the Ubo's side board the 8.6 mm is the other way round: our
interior case trims it, and the size read here is the whole file's.

Of the 186 lines to be placed in 30 published lists, 66 come back drawn: 2 with every figure from a source, 45 with something assumed and said,
19 with a question open; 5 more are a box of the size on the list. It was 25 of 194 before partlib.py had modules, key switches and encoders. The other 115 are asked
about; most are a product's own boards, development boards devboards.py does not have, and names that say no size.

Planned with `loadpath enclosure` (no `--run`; 4 cores, 15 GB, one at a time) beside our hand-written briefs for the same products, which have the makers'
parts and margins chosen by hand:

| product | brief made here | hand-written brief |
|---|---|---|
| TinyWATCH S3 | board, display and cell placed, the cell with its 0.5 mm to swell | all placed, every part held, with a cell 1 mm thinner |
| room multisensor | both parts placed, with the seats of a root sum square: at the worst sizes the board is 0.95 mm short (its board as it was before the modules stood on its sockets, #280). Planned on 31 December the halves came apart in a drop, the air sensor was free one way and 3 ribs were short of their margin | all placed; 2 board stops short of their margin |
| Omi pendant | 7 of 7 placed, without its main board (its list has no size for it) | all placed; the halves come apart in a drop |
| Ubo Pod | the Raspberry Pi 4 and both boards on it placed. The front board is within 0.1 mm of the maker's place up and across and 1.8 mm further in; the side board stands 0.9 mm further out, and which is as built is not known | the Pi with its boards does not fit |
| Near-DAP case | bare board placed (before its USB-C stood on it, #282). Planned on 31 December the halves came apart in a drop | placed; the halves come apart in a drop |

The left column is the layout alone, of 1 January 2027; its halves and holders were not planned again where a date is given. Until then the TinyWATCH's board was 0.03 mm short, its cell 0.37 and its display 0.31,
and the Ubo's front board 3.92 ([#276](https://github.com/connorwhite-online/loadpath/issues/276)). All but the multisensor have the room every seat needs at the worst sizes (0.25 mm a side for a routed board).
The makers' own parts under the same rules, with no margin chosen by hand, show what is still wrong: a light or a row of pins that stands in a hole of its own is asked a seat's margin to that hole's edge. Near-DAP's board is then
refused by 0.20 mm and the multisensor's by 0.93, where their makers draw 0.11 to 0.20 mm round the pins and 0.19 round the light.
So a list alone makes a sound brief for each of the five, and a finished product for none of them yet. Nothing
designed from such a brief has been printed.

One development product has been taken to a finished body, both halves with their STEP, and looked at closely (#250): a sensor puck, 67 x 56 x 24 mm, from its form and a list of
three lines (a XIAO ESP32S3, a 503035 cell, a coin motor). 13.7 g of PA12 (SLS), safety factor 2.05 of 2, all simulated; 71 of 73 interior readings pass, and its USB-C
opening is a slot with round ends, within 0.01 mm, at every depth of the wall. The plan used one stop that was patched in by hand, and the design started from that plan, not from one command. It took 2 h 40 min and 6.9 GB on 4 cores without PARDISO. It is not done: mounts.py does not draw that stop yet; the four ribs beside the board read 1.1 to 1.5 of 2 for a sideways pull on the plug; both leads have no length; and
`python -m loadpath.evals.bodies` fails it for the rims of three snap pockets, two bare plates, a slot that keeps powder, a cell that does not come out again, and gaps of 0.019 mm between faces of the STEP.

`python -m loadpath.evals.flow OUT [NAME ...] [--run]` takes the same products the whole way, each in one run: list, parts, board, wiring, placement, closing and, with `--run`, the
designed halves and their score. No file is edited between steps. It names every thing a step did not hand on to the next, with the area it belongs to.

## What it does not do

- It does not know where a magnet or a motor should sit unless something on the list or the form says so: it goes where the interior has least to carry.
- One port alone does not say which way up its board is. `enclosure` tries both and keeps whichever layout costs less by its own measure; give a second port, or the brief's `rotate`.
- A plug with no published force in connectors.py (USB-B, USB mini-B) loads nothing, and the report says so. HDMI A and C, the 3.5 mm jack, the barrel jack, microSD and
  Ethernet are pushed and pulled only: no maker's side force for them was found, so nobody trips over their cable here.
- Wires, antennas and heat limits have to be added to the brief by hand ([WIRES.md](WIRES.md), [ANTENNA.md](ANTENNA.md)).
