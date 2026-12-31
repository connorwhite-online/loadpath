# Grading the inside of a product

`loadpath interior` reads a finished product, the printed parts and the
bodies of what goes in them, and says how good the inside is: whether every
part is located and held, has room for tolerances, lines up with its
opening, goes in, comes out and stays shut, and how the plastic and the
space are spent. An interior can pass every strength check and fail all of
these.

```
python -m loadpath interior puck-out/enclosure          # what `loadpath enclosure --run` wrote
python -m loadpath interior product.json --out report/  # any product, loadpath's or not
```

It writes `interior.json` and, in `sections/`, a picture per component: the
product cut on three planes through its middle, with how far the component
can slide each way before something stops it (red where it is not located).
Exit code 0 when everything passes, 1 when something fails, 2 when the
product cannot be read. `enclosure --run` runs it too and puts the summary
under `interior` in `checks.json`; it is not part of that file's `ok` yet.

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
component. `held` is a fastening the geometry does not show (a screw, tape);
it is taken as said and reported as `declared`. `insertFrom` is a way in
with more than one leg, as an enclosure study writes it. A taped or glued
component comes away with the printed part it lies on; name another with
`installedOn`. `connector: "usb-c"` says which plug a port takes (read from
the id when it says USB-C). A part whose
material and process have no published accuracy needs `accuracy` (+- mm).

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
| `holding` | each direction: how far the part slides before it meets a stop; a stop is a printed part, or a component itself held that way, never a pouch cell | 2 x floor, plus a cell's `growth` |
| `clearance` | play across each pair of stops; depth of any part inside another | at least floor, plus a cell's `growth`; less warns with the share that jams, under floor / 3 fails (warns where a fastener pulls two parts onto it) |
| `openings` | the port's face against the opening in front of it: centring, room round it (round its mouth when it stands behind the wall), share covered | floor |
| `openings` | plug reach: how far the port's face is inside the surface | USB-IF: 0.2 mm, at most 0.45, or an opening the largest overmould fits |
| `assembly` | taken apart by straight pulls, the given way in, up to three slides and a pull, or a tilt and a slide; a declared snap may flex past its undercut if a beam as long as the part could; what closes the product is fastened | it fits |
| `walls` | the thinnest wall the process can form; spread of thickness | the process's minimum wall |
| `space` | how much of the cavity is filled, how far off centre the contents are, plastic | none: `info` |

`floor` is the play a seat needs so the part goes in when both come out at
their tolerances: the root sum square of the process's accuracy and the
component's. PA12 by SLS (+-0.3 mm) and a routed board (+-0.2 mm) give
0.36 mm; Formlabs' own figure for SLS faces that mate is 0.2 to 0.4 mm.
A seat drawn with that play can come out with twice it; more than that is
a loose part, not a tolerance. Every source, with the date it was read, is
in `loadpath.interior.SOURCES` and in each report.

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

The measure also fails trapped powder or resin, long thin panels that warp,
and suction cups in a resin vat (`processcheck`).

## Real products beside the puck

Three products that people build, from their makers' own CAD, read
the same way with the same limits (2026-12-31):

| product | pass | what fails |
|---|---|---|
| sensor puck, `loadpath enclosure` | 16 of 26 | loose board, battery and motor; no play in three seats; open door |
| multisensor (FDM, snap fit) | 14 of 16 | USB-C face 1.3 mm deep in a 9.6 x 3.6 mm opening; the 0.5 mm skin left over the light pipe |
| TinyWATCH S3 (FDM, screws and a hook) | 36 of 37 | USB-C face 1.9 mm deep in a 10.2 x 4.6 mm opening |
| Omi pendant (milled cups round a resin frame) | 50 of 51 | 0.36 mm walls in the resin frame, where 0.6 mm is the minimum; draft and supports of the milled cups are not read |

All three hold every component; the puck holds none. Reading them found faults
in this check too: a hooked cover, a snap, caps eased by hand, a board drawn
0.01 mm into its ledge, and a port behind the wall were each failed wrongly,
and each was fixed by reading more of the geometry, with a test.

## Not read yet

Strain in a snap's own hook, turning and sliding at once, and an FDM skin
that lies flat on the bed: the multisensor's 0.5 mm one is meant to glow and
prints, but no published minimum for such a skin was found, so it fails.
