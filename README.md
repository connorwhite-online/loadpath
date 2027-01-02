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

## Where it fits

Topology optimization codes stop at a density field. Script CAD and AI CAD
tools draw shapes but don't know the loads. loadpath is the layer between:
load-aware shapes, checked and ready to make.

```mermaid
flowchart TB
  A["Script / AI CAD:<br/>shapes, no loads"] --> L
  B["Topology optimization:<br/>loads, no finished part"] --> L
  L["loadpath:<br/>grown from loads, checked"] --> P["Part file + report"]
```

<p align="center"><img src="docs/images/readme/hero-upper-arm.jpg" alt="A robot-arm upper link grown by loadpath" width="900"></p>
<p align="center"><sub>A robot-arm upper link grown from its loads. A render.</sub></p>

## Quick start

Paste this to your coding agent:

> Install loadpath and connect it to yourself: follow https://github.com/connorwhite-online/loadpath/blob/main/docs/quickstart.md

Then ask it for a part:

> I need a hook to hang my bike on the garage wall.

You don't give it numbers. The agent works out the loads, fit and mount, writes them into a study, runs loadpath and reads the report back ([the hook example](examples/readme/bike-hook/)).

Everything runs on your machine.

## What you get

- **A part file**: STL, 3MF or STEP, watertight, with bores and bolt holes cut to fit.
- **A report**: mass, safety factor, deflection, thinnest wall, and whether every hole, mount and clearance came through.
- **A second analysis**: the delivered mesh is re-analysed on its own, separately from the optimizer. Results are simulated, not yet checked against printed parts ([docs/VALIDATION.md](docs/VALIDATION.md)).
- **Process rules** built into the design: FDM, SLS, MJF, resin and metal printing; 2.5/3/5-axis milling; casting and moulding. A finished STEP can also be checked against sheet-bending and injection-moulding rules (checks only).

## What it can do

Each picture is a result from this repo; detail is in [CAPABILITIES.md](docs/CAPABILITIES.md) and the [gallery](docs/GALLERY.md). "Simulated" means not yet tested on a made part ([VALIDATION.md](docs/VALIDATION.md)).

<p align="center"><img src="docs/images/readme/upper-arm.jpg" width="640"></p>

**Strength at the lowest weight** *(simulated)*. A robot-arm upper link grown from its loads. Bearing seats and bolt holes are cut exactly.

<p align="center"><img src="docs/images/readme/heat-exchanger.png" width="560"></p>

**Heat and flow** *(simulated)*. A two-fluid gyroid heat exchanger for SLS, cut open (left) and with its two fluids cut at the same plane (right). The design check finds them isolated and the mesh watertight.

<p align="center"><img src="docs/images/readme/energy-absorber.png" width="560"></p>

**Energy absorbers from lattice** *(simulated)*. A corner bumper that stops a 5 kg robot dropped 0.9 m (44 J) under a 6 kN limit: 4.6 g of graded gyroid peaks at 5.4 kN, where an even lattice of the same mass peaks at 6.6 kN.

<p align="center"><img src="docs/images/readme/pi3-case.png" width="640"></p>

**Interiors** *(simulated, not printed)*. A Raspberry Pi 3 case, the original on top ([Reiser Lab, Janelia](https://github.com/reiserlab/Fly-Lab-Gear/tree/main/Miscellaneous/Case_RaspberryPi3), CERN-OHL-W-2.0), loadpath's below, then both halves open. 24.0 cm³ of plastic against 30.2.

<p align="center"><img src="docs/images/casting-metal.png" width="640"></p>

**Casting, poured before it is made** *(simulated)*. Shrinkage and risers solved in the mold. Milling reach and cost are estimated the same way.

<p align="center"><img src="docs/images/readme/duct.png" width="560"></p>

**Ducts from their two ports** *(new, simulated)*. A round-to-rectangular air duct, 600 L/min, with its pressure loss (5.5 Pa) and print check. Bend losses are within 10% of published charts; no duct measured.

<p align="center"><img src="docs/images/readme/drawing-so101.png" width="640"></p>

**Dimensioned drawings from a STEP** *(new)*. Datums, sections, hole callouts and a title block, on the SO-ARM101 under-arm part by TheRobotStudio (Apache-2.0).

<p align="center"><img src="docs/images/scan/handlebar-mount.png" width="640"></p>

**Start from what you have** *(new)*. A scan, STEP, KiCad board or URDF becomes the design space.

<p align="center"><img src="docs/images/readme/wires-handheld.png" width="560"></p>

**Cables and wires** *(new)*. Two leads routed inside a handheld shell, each bent no tighter than its allowed radius (4.6 mm against 4.2, 3.4 against 2.8) with the pull on its connector checked.

<p align="center"><img src="docs/images/antenna-s11.svg" width="640"></p>

**Antennas** *(simulated, unproven)*. FDTD solves an antenna in its shell. No bench test yet.

<p align="center"><img src="docs/images/benchmarks/porsche.png" width="640"></p>

**Surfacing, with grades** *(early work)*. Zebra checks on Porsche 911 panels (model by Karol Miklas via PlayCanvas, CC BY-SA 4.0; no affiliation). In the left column, both doors fail their grade. Grades cover panel interiors only, not seams between panels.

Also: printed hinges and snaps, [drawings and assembly guides](docs/SHIP-DOCS.md), [tolerances](docs/TOLERANCES.md), [propellers](docs/PROPELLERS.md), [multi-material](docs/MULTIMATERIAL.md).

<!-- new capability tiles go here: one picture, one plain line, a status word -->

## How it is evaluated

<p align="center"><img src="docs/images/readme/evaluation.svg" alt="Evaluation layers: analytic checks, published experiments, other solvers, real designer parts, held-out parts" width="640"></p>

Every claim carries a label for what it was checked against ([VALIDATION.md](docs/VALIDATION.md)). The checks: closed-form answers, 21 published experiments (fatigue, creep, warp, buckling, bending), a second solver on every delivered part, 59 real open parts across 14 industries, and 38 held-out parts nobody tunes on. Nothing has been tested on a part we printed yet, and held-out parts still fail: in the fourth batch of six, two came out right first try and two false passes were caught. [Full structure and what fails](docs/EVALUATION.md).

## Learn more

- [Everything in detail](docs/CAPABILITIES.md): every feature, speed, case studies, limits, CLI and Python.
- [How it is evaluated](docs/EVALUATION.md): the checks, the parts, what fails.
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
