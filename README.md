<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/loadpath-logo-dark.svg">
    <img src="docs/images/loadpath-logo.svg" alt="loadpath" width="296">
  </picture>
</h1>

**Generative design for manufactured parts, driven by your coding agent.**
Describe the part and how it will be made. loadpath grows it from the loads,
cuts its mounts and holes exactly, checks it with a fresh analysis, and hands
back a part file with a pass/fail report. It knows the rules of 3D printing, CNC
milling, casting and moulding; most of its results so far are printed parts.

<!-- hero: a 16:9 hero image goes here when it is ready -->
<table>
<tr>
<td align="center" width="50%"><img src="docs/images/cases/robot-wrist-link-mjf-part.png" height="380"></td>
<td align="center" width="50%"><img src="docs/images/stress/robot-wrist-link-mjf.png" height="380"></td>
</tr>
<tr>
<td align="center" colspan="2"><sub>A robot-arm wrist link as delivered (left) and its stress from a fresh analysis
(right, blue low to red high). Both images are from 2026-11-03 (MJF nylon, 40.2 g) and may show an older shape than today's design: the current eval of this part delivers 35.0 g at safety factor 2.8 (goal 2.0) under the stricter strength check.</sub></td>
</tr>
</table>

## Quick start

```bash
pip install "loadpath[mcp,fast]"
claude mcp add loadpath -- loadpath mcp   # or any MCP client: {"command": "loadpath", "args": ["mcp"]}
```

No install step is needed with `uvx` (the MCP server is also listed in the official registry as
`io.github.connorwhite-online/loadpath`):

```bash
claude mcp add loadpath -- uvx --from "loadpath[mcp,fast]" loadpath mcp
# Claude Code plugin (server + ship-documentation skill):
# /plugin marketplace add connorwhite-online/loadpath
# /plugin install loadpath@loadpath
```

Then ask your agent:

> I need a hook to hang my bike on the garage wall.

You don't give it numbers. The agent works out the loads and constraints, writes
them into a study, runs loadpath, and reads the report. For this ask it decided:

- **Load**: a bike up to 15 kg, hanging for ten years. Lifting it on or off is 1.5x that, about once a day. A sideways knock is half of it.
- **Fit**: a top tube up to 50 mm wide, held 165 mm out so the handlebars and pedals clear the wall.
- **Mount**: two #10 wood screws into one stud.
- **Material**: PA 12 (MJF), on that run. It tried PETG first, but daily lifting fatigued the printed layers near the screws.

<table>
<tr>
<td align="center"><img src="docs/images/readme/bike-hook.png" width="420"></td>
</tr>
<tr>
<td align="center"><sub>The hook it delivered on 2026-11-21, with the top tube shown in blue. Mass and safety factor are left out until it is re-run: that run predates the 0.1.8 strength fix.
<a href="examples/readme/bike-hook/">Study and script</a>.</sub></td>
</tr>
</table>

Everything runs on your machine.

## What you get

- **A part file**: STL, 3MF or STEP, watertight, with bores and bolt holes cut to fit.
- **A report**: mass, safety factor, deflection, thinnest wall, and whether every hole, mount and clearance came through.
- **A second analysis**: the delivered mesh is re-analysed on its own, separately from the optimizer. Results are simulated, not yet checked against printed parts ([docs/VALIDATION.md](docs/VALIDATION.md)).
- **Process rules**, built into the design (not only checked afterwards): FDM, SLS, MJF, resin and powder-bed metal printing; 3-, 2.5- and 5-axis milling (every void reachable by the cutter, with a time and cost estimate); casting and moulding (no undercuts along the draw, plus sand, investment and die casting simulated: shrinkage, feeding, risers); and a profile extruded from plate (waterjet, laser). A finished STEP can also be checked against machining, injection-moulding and sheet-metal bending rules; those three are checks only, loadpath does not design sheet-metal or injection-moulded parts yet.

## What it can do

- **Lightweight structural parts**: brackets, links, mounts, hooks, cranks.
- **Products inside a designer's exterior**: place the board, battery and ports, then design the interior for drops, feel and heat ([docs/ENCLOSURE.md](docs/ENCLOSURE.md)).
- **Start from what you have**: a STEP file, a 3D scan, a KiCad board, a robot's URDF, or a generated mesh.
- **Printed joints instead of hardware**: coarse threads, hinges and snaps sized from the load, the layers, the print's tolerance and creep, drawn exactly ([docs/JOINTS.md](docs/JOINTS.md)).
- **Lattices and heat exchangers**: graded gyroids and strut lattices, with flow and heat solved.
- **More physics**: buckling, fatigue, impact, flexures, print warp, casting, antennas.

## Where it fits

Topology optimization codes stop at a density field. Script CAD and AI CAD
tools draw shapes but don't know the loads. loadpath is the layer between:
load-aware shapes, checked and ready to make.

<!-- gallery:start -->

## Examples

Parts from the eval suite, each re-analysed on the delivered mesh. Blue arrows are loads, red is space to keep clear. Simulated results: every view, stress map and number is in [docs/GALLERY.md](docs/GALLERY.md).

<table>
<tr>
<td align="center" valign="top"><img src="docs/images/cases/arm-link.png" width="250"><br><b>arm link</b><br><sub>55.3 g</sub></td>
<td align="center" valign="top"><img src="docs/images/cases/bell-crank.png" width="250"><br><b>bell crank</b><br><sub>23.4 g</sub></td>
<td align="center" valign="top"><img src="docs/images/cases/printed-hook.png" width="250"><br><b>printed hook</b><br><sub>24.2 g</sub></td>
</tr>
<tr>
<td align="center" valign="top"><img src="docs/images/cases/robot-upper-arm.png" width="250"><br><b>robot upper arm</b><br><sub>207.7 g</sub></td>
<td align="center" valign="top"><img src="docs/images/cases/robot-wrist-yoke.png" width="250"><br><b>robot wrist yoke</b><br><sub>17.3 g</sub></td>
<td align="center" valign="top"><img src="docs/images/cases/mbb-beam.png" width="250"><br><b>mbb beam</b><br><sub>13.8 g</sub></td>
</tr>
</table>

<sub>These images are from 2026-11-03 (`6c97b57`, `python docs/gallery.py`) and may show older shapes than today's designs. Safety factors are left off the cards. Masses and safety factors have moved since these images were rendered (for example the printed hook is now 34 g, designed for its print layers, and the strength check since 0.1.8 reads bending beside supports); the current rows are in `loadpath/evals/baselines/full.json`.</sub>

<!-- gallery:end -->

## Learn more

- [Everything in detail](docs/CAPABILITIES.md): every feature, speed, case studies, limits, CLI and Python.
- [Quickstart](docs/quickstart.md) and [tutorials](docs/tutorials/): from install to a checked part.
- [Documentation index](docs/README.md): every topic page, grouped.
- [For agents](docs/agents.md): connecting the MCP server and the loop. The agent's own guide is [loadpath/SKILL.md](loadpath/SKILL.md).
- [Vision and gaps](docs/VISION.md): where Class-A surfacing, editing and validation stand, and what is not done.
- [How much to trust it](docs/VALIDATION.md): what each model has been checked against. Results are simulated.
- [Study reference](loadpath/README.md): every study field and the report.

## Contributing

Bug reports and ideas are welcome as [issues](https://github.com/connorwhite-online/loadpath/issues). See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT

<!-- mcp-name: io.github.connorwhite-online/loadpath -->
