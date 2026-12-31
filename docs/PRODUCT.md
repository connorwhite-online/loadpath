# A form and a parts list in, a design out

A person has the outside of a product and a list of what goes in it. `loadpath product` turns the two into an ordinary brief for
[`loadpath enclosure`](ENCLOSURE.md), and says first what it had to assume and what it does not know.

```
python -m loadpath product form.stl parts.csv --use hand --material pa12 --process sls --out out/
```

The form is the outside alone, a closed mesh or STEP, with its openings cut in it. The list is what the person has: CSV, TSV, a Markdown
table, JSON, KiCad's BOM export. A line's part comes from its maker's figures, the board's own file, the CAD in a `File` column or
the size on the line. A board can be its `.kicad_pcb` or a STEP of it with its parts on: its ports are read from the file
([boardstep.py](../loadpath/boardstep.py)), so they are matched to the form's openings.

It prints a short list and writes the same to `out/product.json`:

- what each line became, or why it is not a part to place (a screw, a resistor on a board, tape);
- **Assumed**: every figure nobody gave or published, with what it was taken from;
- **Needed before it can be placed**: each missing thing with its question, and sometimes an offer;
- which opening each port shows in, which openings nothing on the list shows in, and which are proposed. A proposed opening is never cut unasked.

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
| `OPENING.shows` | a part and its side, `board:-y`, or `air` | air |

A figure nobody asked about can be told the same way: `mass` (g), `watts`, `maxTemp` (C), `growth`, `tolerance` and `margin` (mm), as `board.margin=0.1`.

With nothing needed missing, `out/product.brief.json` is a brief like any other: read it, change it, run it again. `--run` hands it to
`loadpath enclosure --run`. Over MCP the same is `loadpath_product`.

## What it decides, and from what

| in the brief | from |
|---|---|
| wall (`skin`) | the thinnest the process makes (dfm_reference.py); `enclosure` thickens it where a load asks |
| loads | `loads.use` ([useloads.py](../loadpath/useloads.py)) and each plug's own standard ([connectors.py](../loadpath/connectors.py)). No squeeze or press is invented |
| which way a board goes in | its ports: of the 24 quarter turns, those that bring every port to its own opening. Two ports usually leave one, one port leaves two |
| where a part sits | its ports; with none, `enclosure`'s own rules |
| the split | searched by `enclosure` |
| which side is down | assumed: the form's -z |

Every figure in the brief has a row under `sources` in `product.json`: `datasheet`, `standard`, `code` (read out of the part's name by a stated
rule), `given`, `cad` or `assumed` ([partrecord.py](../loadpath/partrecord.py)).

RESULTS

## What it does not do

- It does not know where a magnet or a motor should sit unless something on the list or the form says so: it goes where the interior has least to carry.
- One port alone does not say which way up its board is. `enclosure` tries both and keeps whichever layout costs less by its own measure; give a second port, or the brief's `rotate`.
- A plug with no published force in connectors.py (HDMI, Ethernet, an audio jack) loads nothing, and the report says so.
- Wires, antennas and heat limits have to be added to the brief by hand ([WIRES.md](WIRES.md), [ANTENNA.md](ANTENNA.md)).
