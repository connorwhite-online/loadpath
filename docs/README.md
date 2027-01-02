# Documentation

Start with the [quickstart](quickstart.md), then [for agents](agents.md). Every feature is listed in [CAPABILITIES.md](CAPABILITIES.md). The study format is in [loadpath/README.md](../loadpath/README.md).

## Start here

- [Quickstart](quickstart.md): install to a checked part.
- [Tutorials](tutorials/): worked examples (FDM bracket, SLS lattice, heat exchanger, STEP import, robot-arm link, and more).
- [For agents](agents.md): the MCP server and the loop an agent follows. The agent's own guide is [loadpath/SKILL.md](../loadpath/SKILL.md).
- [Capabilities](CAPABILITIES.md): everything loadpath can do, in detail.
- [How much to trust it](VALIDATION.md): what each model has been checked against. Results are simulated.
- [How loadpath is evaluated](EVALUATION.md): the layers of checks, the real parts and industries, the held-out set, what fails today.
- [Fit and assembly](FIT.md): what a pass promises about parts going together, what each check cannot see, and how many known faults it misses.
- [Interior reviews](INTERIOR-REVIEWS.md): real products cut open next to what loadpath made of them, and what is wrong.
- [One render in](ONESHOT.md): a product picture and a parts list to a finished product, the benchmark and its score.
- [Vision and gaps](VISION.md) and [what to work on next](NEXT.md): what is not done.
- [Resurfacing status](RESURFACING-STATUS.md): the measured numbers behind the vision's surfacing paragraph.
- [Case studies](case-studies/) and [gallery](GALLERY.md).

## By topic

- **Strength and process:** [physics](PHYSICS.md), [materials](materials.md), [slicer](slicer.md), [build simulation](BUILDSIM.md), [impact and vibration](IMPACT.md), [joints](JOINTS.md), [tolerance stack-ups](TOLERANCES.md), [fuses](FUSES.md), [mechanisms](MECHANISMS.md), [casting](CASTING.md), [multi-material](MULTIMATERIAL.md), [stock](STOCK.md), [bent sheet metal](SHEETMETAL.md), [injection-moulded parts](MOULDED.md), [choosing the process](EXPLORE.md).
- **Products and enclosures:** [a form and a parts list](PRODUCT.md), [enclosures](ENCLOSURE.md), [exteriors in](EXTERIOR.md), [shells](SHELLS.md), [generated exteriors](SHROUD.md), [push pads](SWITCH.md), [feel](FEEL.md), [cooling](COOLING.md), [antennas](ANTENNA.md), [wires](WIRES.md), [KiCad](KICAD.md), [capture](CAPTURE.md), [stability](STABILITY.md).
- **Inputs:** [CAD import](IMPORT.md), [scans](SCAN.md), [field-driven design](fields.md), [selectors](SELECTORS.md), [build in one run](BUILD.md), [results bundle](BUNDLE.md), [shipping documentation](SHIP-DOCS.md), [shop drawings](DRAWING.md).
- **Surfacing:** [organic surfacing](SURFACE.md), [resurface](RESURFACE.md), [freeform](FREEFORM.md), [surface editing](SURFACE-EDIT.md), [Class-A checks](CLASS-A.md), [rebuild](REBUILD.md).
- **Fluids and rotors:** [airflow](AIRFLOW.md), [ducts](DUCTS.md), [external flow](EXTERNAL-FLOW.md), [fans](FANS.md), [propellers](PROPELLERS.md).
- **Comparison and benchmarks:** [benchmarks](BENCHMARKS.md), [benchmark models](BENCHMARK-MODELS.md), [nTop parity](NTOP-PARITY.md), [calibration against real prints](CALIBRATION.md).

## Development notes

Dated run logs, experiment records and internal audits are in [development-notes/](development-notes/). They are the evidence behind the pages above, kept as written, and are not needed to use loadpath: [speed log](development-notes/SPEED-LOG.md), [ground-truth evals](development-notes/TRUTH-EVALS.md), [search convergence](development-notes/CONVERGENCE.md), [assumption audit](development-notes/assumption-audit.md). [GENERAL-DESIGN.md](GENERAL-DESIGN.md) holds the gap table that [NEXT.md](NEXT.md) cites.
