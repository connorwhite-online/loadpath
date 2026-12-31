# loadpath

Generative design for parts you are going to make: print, mill, cast or mould. An agent turns a plain
request into a study (what the part must keep, what it must avoid, where it is
held and how hard it is pushed); loadpath
removes material until only the load path is left, meshes the result as a
watertight part, shaped for the process you chose, with exact bores and faces, and then checks that part
with a fresh finite element analysis in real units.

The methods are standard and published, and the code is meant to be read.
What each model has been checked against is in
[docs/VALIDATION.md](../docs/VALIDATION.md); nothing has been physically
tested yet.

- **SIMP topology optimization** on a voxel grid: density per cell, penalized
  stiffness, a cone density filter for a minimum member size, Heaviside
  projection with continuation for crisp 0/1 designs, optimality-criteria
  updates, multiple load cases, symmetry planes.
- **Overhang control** for a chosen build direction (Langelaar's AM filter):
  material that would need support earns nothing, so parts grow their own
  45° supports. Any direction, including tilted ones (`am.TiltedAMFilter`).
- **Print-aware design** (`process`): layered (transversely isotropic)
  stiffness about the build direction in verification, with the layer bond
  checked; the safety-factor search sizes the part against it, and the
  optimizer can design with the layered stiffness too (`anisotropic`, off by
  default: on the motor mount and hook it did not beat isotropic, see am.py). `"buildDirection": "auto"` compares the six directions on a coarse
  grid by successive halving (all half-way, the best three finished) and keeps the strongest per gram
  (`orient.py`). Every layered result
  is sliced like a slicer would (`printcheck.py`: bridges up to 15 mm are
  fine, mid-air islands, support volume, bed contact and tipping) and written
  as a 3MF standing the way it was designed to print (`threemf.py`).
- **Durability for printed plastics** (`durability.py`): load cases with
  `cycles` get a fatigue life (Ezeh and Susmel's design curve for printed
  PLA, max stress in the cycle, Miner's rule across cases, the layer bond
  checked in fatigue too), cases with `hours` get creep rupture and crept
  deflection, and fasteners report how much preload relaxes away, all at the
  service temperature through the modulus-retention tables. Optional
  `durability.constrain` sizes the part for them.
- **Minimum member size** (robust formulation): stiffness is credited to the
  eroded design and the delivered part is the opened one (robust
  formulation), so no sub-minimum skins or webs.
- **MMA** (Svanberg's Method of Moving Asymptotes, implemented here from the
  published method) for minimum mass subject to stress and deflection
  limits, with relaxed, adaptively normalized P-mean stress aggregation and
  adjoint sensitivities.
- **Linear elastic FEA** with 8-node hexahedra, solved by conjugate gradient
  with a smoothed-aggregation multigrid preconditioner (pyamg). Checked against
  Euler-Bernoulli beam theory in the tests.
- **Exact reconstruction**: marching cubes on the smoothed density, then
  manifold3d booleans that add back the preserved geometry and cut the
  keep-outs exactly, so a 22mm bearing seat is 22mm.
- **Verification of the delivered mesh**, not the density field: mass, peak
  von Mises stress and safety factor per load case, deflection, keep-out
  intrusion and preserve loss (exact booleans), body count, thinnest member.

Units are fixed: millimetres, newtons, megapascals, g/cm³.

## Quick start

```bash
pip install "loadpath[render]"
python -m loadpath check study.json          # validate, show the voxel problem
python -m loadpath run study.json --out out  # optimize, mesh, verify, render
```

`out/` gets one STL and one render per outcome, and `report.json` with the
numbers. Progress streams to stderr as one JSON object per line.

### For agents (MCP)

`pip install "loadpath[mcp,fast]"`, then add a local server to any MCP client
(Claude Code, Cursor, Claude Desktop):

```json
{"mcpServers": {"loadpath": {"command": "loadpath", "args": ["mcp"]}}}
```

Tools: `loadpath_guide` (the study format), `loadpath_schema`,
`loadpath_examples`, `loadpath_check`, `loadpath_start`, `loadpath_status`
(outcomes, STL paths and renders), `loadpath_lattice`,
`loadpath_heat_exchanger`, `loadpath_size_heat_exchanger`, `loadpath_jobs`,
`loadpath_cancel`, and checks on any mesh file: `loadpath_check_printability`,
`loadpath_check_isolation`, `loadpath_check_fit`, `loadpath_import_cad` (a STEP/STL part as a draft study), and `loadpath_scan` (a lidar scan or splat in, a study round the scanned object). Everything runs on the agent's own machine; jobs live in
`~/.loadpath/jobs` (`LOADPATH_HOME`). See [docs/agents.md](../docs/agents.md).

From Python:

```python
from loadpath.spec import study_from_dict
from loadpath.study import run_study

result = run_study(study_from_dict(study))
best = result.outcomes[result.best]
best.mesh.export("part.stl")
print(best.report["mass"], best.report["safetyFactor"])
```

### See it in 3D

`loadpath.viewer` writes one HTML file a person can open in any browser: orbit
the part, colour it by von Mises stress, safety factor or displacement for
each load case (or the worst of them), scrub or animate an exaggerated
deformation, cut it open with a section plane, hover to read the value under
the pointer, put two outcomes (or the part it replaces) side by side, and play
the optimization back iteration by iteration, every run of a safety-factor
search in order.

```python
from loadpath.viewer import HistoryRecorder, study_viewer

rec = HistoryRecorder()                        # keeps the density field every 2 iterations
result = run_study(study, on_progress=rec)
study_viewer(result, "part.html", history=rec, outcomes="all",
             baseline="old-part.stl")          # optional: verified under the same loads
```

The page carries its own data (a few MB) and loads three.js from a CDN.
`heat_exchanger_viewer(mesh, spaces, report, "hx.html")` does the same for
`design_heat_exchanger(..., fluid_meshes=True)`: each fluid is a layer, and
the section plane shows the two networks interleave. `Viewer` is the scene
underneath, for anything else (`add_part` with fields, `add_overlay`,
`add_arrow`, `add_study_context`).

## The study

```json
{
  "name": "arm-link",
  "designSpace": [{"type": "box", "min": [-16, -18, -12], "max": [156, 18, 12]}],
  "preserve": [
    {"id": "shoulder-boss", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 24, "r": 16}},
    {"id": "wrist-boss", "shape": {"type": "cylinder", "center": [140, 0, 0], "axis": "z", "length": 24, "r": 15}}
  ],
  "keepOut": [
    {"id": "shoulder-bearing", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 30, "r": 11}},
    {"id": "wrist-bearing", "shape": {"type": "cylinder", "center": [140, 0, 0], "axis": "z", "length": 30, "r": 11}},
    {"id": "cable-channel", "shape": {"type": "cylinder", "p0": [30, 0, 0], "p1": [110, 0, 0], "r": 5}}
  ],
  "supports": [{"region": "shoulder-bearing"}],
  "loadCases": [
    {"name": "payload", "loads": [{"region": "wrist-bearing", "force": [0, -20, 0]}]},
    {"name": "side", "loads": [{"region": "wrist-bearing", "force": [0, 0, 8]}]}
  ],
  "material": "pa12",
  "goal": {"safetyFactor": 3.0},
  "minMember": 3.0,
  "symmetry": ["z"],
  "resolution": {"maxElements": 40000}
}
```

<!-- study fields: generated by `python -m loadpath.schema --reference`; tests/test_doc_claims.py keeps it current -->
| Field | Meaning |
| --- | --- |
| `name` | Used to name the output files. |
| `description` | Free text for people; the solver ignores it. |
| `designSpace` | Shapes material may occupy (their union). |
| `preserve` | Geometry kept exactly: bosses, mounting faces, tabs. Pinned solid in the optimization and unioned back exactly. |
| `keepOut` | Volume that must stay empty: bores, bolt access, cable runs, mating parts, a fluid's volume. Cut exactly at the end. `wall: 1.5` keeps 1.5 mm of material round it, pinned solid (a duct's or plenum's skin; see pressure below). A cylinder takes `fit`: `"press"`, `"transition"`, `"slip"`, `"clearance"` (against `mate`, the mating diameter, default the cylinder's), `"close"`/`"normal"`/`"loose"` (bolt holes), `"nominal"` (hold the drawn size: the default once a process is given) or `"none"`; the hole is redrawn for the process's hole bias, and `finish: "auto"` draws it undersize for a reamer when the process can't hold the fit. See `fits.py`. |
| `retain` | What a part is FOR beyond its loads: a hook's lip that keeps its wire on, a clip's jaw. A cage of preserved material round each object, minus the object's sweep along each opening (physics of caging: the object cannot leave but through the openings). The optimizer designs what carries the load. |
| `fasteners` | Optional bolted joints as interfaces: `{id, size: "M5", seat, direction, grip, end: "face"\|"thread"\|"none", headOn: "this"\|"mating"}`. A screw driven from the mating part into this one is `headOn: "mating", end: "thread"`. Adds a seat ring and a face ring or thread sleeve (preserve), the bore and the head and driver path (keep-outs, `<id>-bore`, `<id>-head`), and a self-balanced `preload` case, so the optimizer grows the clamp path instead of keeping a solid boss. Sizes: `hole`, `head`, `wall` (seat ring beyond the head), `ring` (ring thickness), `driver` (head path length, default 60 mm), `threadLength`, `insert`, `sleeveWall`, `preload` (N), `fit` (the clearance hole: `"close"`, `"normal"` (ISO 273 medium, default) or `"loose"`); `loadpath schema study` describes each. See `fasteners.py`. |
| `hardware` | Bought bearings, pins and shafts read against the seats' reactions: static and life ratings, bending and shear, fatigue (report.hardware). |
| `machineElements` | Shafts, springs, spur gears and fillet welds read by closed forms: deflection, critical speed, rate, tooth root and throat stress (report.machineElements). |
| `fuses` | Designed weak links: a printed shear pin or tension link that holds every service load and breaks before the part behind it does. Each is sized from its service cases to the smallest section that holds them on its weakest print, and every crash case through it is capped at the strongest print's break force at impact rate (impact.maxForce). report.fuses gives the size and the window (docs/FUSES.md). |
| `stock` | Optional bought members the part is built round: `{id, type: "tube"\|"rod"\|"plate", material, od, wall, from, to, joint}`. Each is a body in every analysis with its own (orthotropic) material: a carbon tube between printed nodes. `material` is a stock card (`loadpath materials --stock`: `cfrp-pultruded`, `cfrp-roll-wrapped`, `cfrp-fabric`, `cfrp-quasi-isotropic`), a library metal, a card with its own `layup`, or measured constants. `joint` is `{type: "bond"\|"clamp"\|"pin", span, adhesive, gap, sleeve, friction, fasteners, clampForce, diameter, at}`; without a `span` it stands for every stretch of the member inside the design space. Adds the member's seat (keep-out `<id>`, sized for the process), a preserved sleeve per joint and a clear zone round its free stretches; a load or support naming `<id>` acts on the member. The report's `stock` block gives each member's section forces, stresses, wall and column buckling, and each joint's bond shear and peel, clamp slip, pin bearing and wall crushing, with safety factors that count in the pass/fail. See [docs/STOCK.md](../docs/STOCK.md). |
| `supports` | Where the part is held: a region id or an inline shape, with `fix` = `"all"` (default), axes like `"xz"`, or three booleans. Optional when every load is a pressure on a sealed cavity. Every report lists what each support carries (`report.reactions`: per case the force the part puts on it, N, the moment about its centroid, N·mm, and its share of the total; read as `f - K u` at its nodes, so pins and partly held supports read right and the forces sum to the load; a beam on two supports splits by the lever rule within 2%). `maxForce` (N) and `maxMoment` (N·mm) cap a support, such as a bolt or bearing rating, and are held by the search like the safety factor; the split between supports is set mostly by where they are, so a cap far under its statics share cannot be met by adding material. See `tests/test_reactions.py`. |
| `skin` | Optional skin-and-rib: `1.2` or `{thickness: 1.2, open: ["-z"]}` keeps that many mm of the design space's outer surface as a solid wall (except on the `open` faces) and designs only what is behind it, so the optimizer grows ribs under a skin instead of a free-form part. |
| `shroud` | Optional generated exterior (shroud.py, docs/SHROUD.md): `{thickness: 2, conceal: ["cable-channel"]}`. No drawn exterior: a coarse free seed, a smooth envelope round it, the interfaces and the `conceal` ids (a channel, a board), shape steps from the skin's own load share (lightest skin as stiff as the seed), then the envelope is the design space and a `skin` of `thickness` lines it. Bores cut through; drains as usual. Not with `skin`. `reach`, `smooth`, `gap`, `rounds`, `step`, `seedFraction`, `seedCells`, `seedIterations`, `openings`, `pitch`. `loadpath shroud study.json --out d` writes the expanded study (for `loadpath split`) and envelope.stl. |
| `loadCases` | Each a list of forces (N) on regions. The optimizer stiffens for all cases together; verification reports each. Optional `cycles` (times applied over the part's life: fatigue), `hours` (time held: creep) and `temperature` (C). A case can be a hit instead of a force: `"impact": {"energy": 6.2}` (J), or `{"velocity": 4.0, "mass": 0.3}`, with an optional `crusher: {distance: [...], force: [...]}` (a bumper's force-crush curve, e.g. a field graph's impact report). The loads then only say where and which way; the force is what stops the energy through the crusher and the part together, springs in series, with the part's give read from the design itself in the optimizer and on the delivered part. On an `inertiaRelief` part leave `mass` out: the body's own inertia gives the mass it presents at the patch (a corner hit spins it and stops less). `report.cases[].impact`: peak force, the bumper's rigid-backing force, energy split, crush and deflection, and `linear` (false past 5% of the part's size). See docs/IMPACT.md. |
| `loads` | Shorthand for a single load case. |
| `material` | A name (`pla`, `petg`, `abs`, `asa`, `tpu`, `pa-cf`, `pa12`, `pa11`, `pa12-gb`, `tpu88a`, `resin`, `resin-tough`, `resin-rigid`, `alsi10mg`, `ti64`, `316l`) or `{E, nu, strength, density}`. A list solves the goal for each and pools the outcomes. |
| `goal` | `{"volumeFraction": 0.25}` keeps that share of the design space. `{"safetyFactor": 3}` and/or `{"maxDeflection": 0.5}` (mm, at the loads) search for the lightest part that meets them in every case. `outcomes: [0.2, 0.4]` adds a trade-off gallery. `"method": "constrained"` (experimental) minimizes mass with the limits as MMA constraints instead of searching over volume fractions. |
| `minMember` | Thinnest member, mm (default: 2 x the process's minFeature, else 1.4 for the filter). |
| `minHole` | Narrowest hole or gap, mm (default: the process's minHole, else none). The optimizer pays for the material a hole this narrow would close up with, and the delivered part has it closed. |
| `drains` | Escape holes into voids the optimizer sealed: 'auto' (default) for powder and resin processes and LPBF, true, false, or options. The holes are drilled where the wall is thin and the strain energy low, then the design re-converges round them. |
| `symmetry` | Mirror planes through the design-space centre, by normal axis, to hold on top of the ones the run finds itself: a problem that is its own mirror image (same shape, pinned regions, supports and load cases) is designed mirror-symmetric without being asked. A one-way sideways load is not symmetric; give it as "direction": "any" or add the opposite case. false: hold none and do not look. |
| `mesh` | How the delivered surface is drawn from the optimized field. Larger radii give joints that read as grown rather than assembled; both only ever add material. |
| `resolution` | `maxElements` (default 60,000) or an explicit `pitch` in mm. |
| `maxIterations` | Optimizer iterations per outcome (default 120). |
| `structure` | `loadpath enclosure --run`: how the inside of a skin is designed. ribs (default): an even wall with ribs and webs sized to the loads (skinribs.py), and the search where those do not hold or the loads are not plain forces; search: the general optimizer at once. `run` ignores it. |
| `onePiece` | Hold the part in one piece from the first run: held at one support and free at the others, it must locate them at least as stiffly as a bar of the minimum member between them (the part handled and installed). Without it the requirement comes on by itself once a run comes out in pieces that each stand on their own supports (two halves on their own screws), and that run is made again; true saves that first run. |
| `gravity` | [x, y, z] in m/s² (down at 1 g is [0, 0, -9.81]): the part's own weight in every load case |
| `vibration` | Optional natural-frequency floor (nTop's natural frequency constraint): `{minFrequency: 80, masses: [{region\|shape, mass}], modes: 3, inOptimizer: true}` (Hz, kg). The delivered part, clamped at its supports and carrying the masses, must reach `minFrequency` in its first mode; the search holds it with the safety factor (the fraction it needs goes as the frequency squared), and with `masses` the optimizer also stiffens the part against them shaken along x, y and z (stiffness-only inertial cases, scaled to the largest real load). `report.vibration`: frequencies, effective mass fractions, the first mode's main axis. Needs `safetyFactor` or `maxDeflection`. See `tests/test_vibration.py`. `excitations: [{name, band: [lo, hi], maxAmplification}]` keeps every mode out of a band a forcing sweeps (a rotor's once-per-rev and blade-pass lines over the throttle range): a mode inside is at resonance at some speed (magnified 1 / the material's loss factor), `maxAmplification` widens the band to where a mode at its edge is magnified that much, and `report.vibration.excitations` lists the modes in each band and the worst magnification. `minFrequency` is then optional. With a `thermal` block the modes are the warm part's (each cell's modulus at its own temperature). The optimizer holds the floor and the bands itself (`inOptimizer`, default true): it computes the density design's own modes each iteration, free-free with its carried masses and rigid bodies for an `inertiaRelief` part, with exact gradients, as constraints in the min-mass method and a penalty in the volume search (`modalopt.py`). A mode inside a band is driven over its top, never down (the cheapest way to lower a mode is to cut the part in two). The optimizer's modes are the cold part's; the check on the delivered mesh reads the warm one. |
| `inertiaRelief` | Optional `true`, for a part nothing holds (a drone arm, a thrown or dropped part, a bracket in orbit): no `supports`; each case's loads are balanced by the part's own inertia (the rigid acceleration they give it, `f - M Phi a`) and a 3-2-1 hold that takes nothing keeps it still, as Nastran's SUPORT and nTop's static analysis with inertia relief do. The optimizer rebalances against the design's own mass every iteration (its sensitivity carries the inertia term), verification against the delivered part's; deflections are reported less the rigid motion. A free bar pushed at one end reads its peak bending stress within 15% of beam theory (4FL/27 at two thirds along). Not with gravity, thermal, loads of unknown direction or the constrained method. See `tests/test_inertia_relief.py`. |
| `massProperties` | Optional, for a part that moves: `{axis: {through, direction}, maxInertia, inertiaWeight}`. Every report gives `massProperties` (mass, centre of mass, inertia tensor about it, principal moments; kg mm²) whether or not this is set. With an `axis` (a robot link's joint) each cell's cost in the optimizer is `(1 - w) + w r²/mean r²` (`inertiaWeight` w, default 0.5), so material near the axis comes cheaper: on the test link the same mass and stiffness turned with 10% less inertia. `maxInertia` (kg mm²) caps the delivered part's inertia about the axis in the search. |
| `aero` | Optional: rotors or fans whose streams the part sits in, `{rotors: [{name, center, axis, radius, hub, thrust, ducted, cd}], inOptimizer: true, gramsPerNewton}` (mm, N). Each stream is followed along its tubes from momentum theory (narrowing behind an open rotor, widening ahead), and the first material a tube meets drags `cd q` on the tube's section. The optimizer charges that drag in its material budget as the mass a hovering craft would carry for the same thrust (drag / 9.81), so it moves structure out of the stream exactly when that is lighter overall; `report.aero` gives the delivered part's drag per rotor and `report.effectiveMass` (mass plus the drag's equivalent) is what the search compares. A rotor's `duct` `{tipGap, lipRadius, lengthAbove, lengthBelow, diffuserAngle, outerRadius}` reports what the duct gives against the same rotor in the open at equal induced power (momentum theory less the lip's entrance loss, wall friction and the tip gap's leak), the thrust its lip carries, and at `cruiseSpeed` (m/s) its drag; the gain is credited in `effectiveMass`. See [EXTERNAL-FLOW.md](../docs/EXTERNAL-FLOW.md#structure-in-a-rotors-stream). |
| `thermal` | Optional heat in the part, in every load case: `{ambient, stressFree, temperatures: [{region\|shape, t}], heat: [{region\|shape, watts, spread}], convection: h or [{h, region\|shape, fluid}], conductivity, expansion, soften, specificHeat, cycle: {period, on, cycles}}` (C, W, W/(m² K)). The part's own temperature softens it (the card's retention curve) and its expansion, where supports or cooler material stop it, is a load; the optimizer designs for both and verification checks stress with the free expansion taken off and strength derated. With `cycle` the heat is on for `on` seconds of every `period`: the repeating temperature cycle is solved, the part designed for its hot moment, checked hot and cold, and `cycles` count toward thermal-cycling fatigue (`fatigueWeight`, experimental, also designs against it; it does not yet hold up on finer grids) (durability). Examples: `examples/thermal/motor-mount-hot.json`, `examples/thermal/motor-mount-cycle.json`. |
| `printDirection` | Optional, `+x` … `-z` or a vector `[x, y, z]`: the direction layers stack. Turns on overhang control (Langelaar's AM filter), so the optimizer's own surfaces are self-supporting at 45°. |
| `extrusion` | Optional axis (`x`, `y`, `z`): the part is a profile extruded along it, cuttable from plate (waterjet, laser, 2.5-axis milling). |
| `maxMember` | Optional thickest member in mm (at least 2 x `minMember`): a local volume limit, so thick members hollow out or split. |
| `milling` | Optional, the part is machined: `{axes: 3, directions: ["+z"], toolDiameter: 6}`. Every void must be reachable by a cutter coming straight in from one of the `directions` (default `+z`; `axes: 5` is 3+2 positional from all six sides; `axes: 2.5` also puts pocket floors on `stepDown` levels). Slots and inside corners narrower than `toolDiameter` are filled (counted inside the optimization once the design is sharp, and exactly at delivery). A cutter stands out of its holder at most `reach` of its own diameters (default 4), with the holder clear of the part; a deeper cut takes a wider stock cutter (8 to 20 mm), and what none reaches is filled. The report's `manufacturing.machining` gives tool reach (`toolUnreachableVolume`, `beyondReachVolume`, `maxStickoutToDiameter`), setups including each further side a drawn opening must be cut from (`drillingSides`), and a rough time and cost estimate (roughing, rest and finishing minutes; machine, setup and stock dollars) with per-family default rates you can override in `rates: {roughingRate, finishFeed, stepover, stockPerKg, machinePerHour, perSetup, stockMargin}`. |
| `casting` | Optional, the part is cast or molded: `"+z"` or `{draw: "+z", sides: 2}`. No undercuts along the draw: with 2 sides the mold halves pull both ways (every line along the draw crosses the part once); with 1, one half pulls off a flat parting plane. `draft: 1.5` (degrees) leans every wall in from the parting plane (`parting`: its coordinate along the draw; default the widest section) on the delivered part, and `manufacturing.draft` reads the draft facet by facet (`underDraftedArea`, `p5Draft`); bores, bosses and mounting faces are interfaces, left exact and counted apart. |
| `explore` | `loadpath explore`: solve the study once per manufacturing method and material, with cost and lead time, ranked (explore.py). `run` ignores it. |
| `interfaces` | `loadpath build` (docs/BUILD.md): the features that must be exact, as CAD solids. The body between them is filled from the exterior and the skin; they are added and cut last, with exact booleans, so their edges and rounds arrive as drawn. |
| `components` | `loadpath build`: the bought parts inside, as solids where they sit. Each gets its pocket, its clearance and its way in, all checked. |
| `joints` | `loadpath build` (docs/JOINTS.md): printed threads, hinges and snaps, sized from their load (joints.py), drawn as exact solids (jointcad.py) and checked again at the walls measured on the delivered part; mating screws and pins are written to out/joints/. |
| `targetMass` | The mass the part is solved to, heavier or lighter, by wall thickness. |
| `thin` | `loadpath build`: drawn features thinner than the process's minimum wall that the design needs (a snap lip, a living hinge). Only material between drawn surfaces can be declared: what the body's cavity leaves thin is the build's to fix, and fails whatever is declared. |
| `assert` | `loadpath build`: features checked on every build; one that fails fails the build. |
| `references` | `loadpath build`: concept images or a reference solid the part is scored against from fixed cameras, with a side-by-side sheet each build. |
| `switch` | `loadpath switch`: a target-force push pad (switch.py). Minimize volume so a press anywhere on the touch area fires a switch under the output at a chosen force: a ceiling (any gradient) and a floor per press point, with optional press travel, skin clearance and hold cases. Pair it with `skin` so the exterior is kept as a thin cosmetic layer and the rest is design space. `run` ignores it. |
| `feel` | `loadpath feel`: design the inside of a fixed exterior for how it feels (feel.py). Minimum volume, with each target a stiffness window between where it is held and where the load comes in: `touch` (a zone of the exterior under a fingertip: pliable, firm, or a window; `contrast` sets how distinctly zones differ; `skinThickness` thins the skin under a zone), `squeeze` (a grip gives `travel` mm at `force` N), `drop` (a part of `kg` dropped `height` m sees under `maxG` and moves under `maxTravel`), `isolate` (handling vibration from `band` Hz up reaches a part at under `maxTransmissibility`, a soft mount; or its resonance stays over a handling band `upTo` Hz, a stiff one). Pair it with `skin`; a `switch` block in the same study is designed together with it. A study with a feel block needs no supports or load cases. `run` ignores it. |
| `split` | `loadpath split`: cut the exterior into a base and a cover with a lip, screw posts and snaps inside the skin (shells.py; `loadpath schema split`). `run` refuses a study that still has one: split it first and run each half |
| `cooling` | `loadpath cooling`: design the inside of a fixed exterior around the heat its parts make (cooling.py). Minimum volume, with each component's hottest point under its `maxTemp` and the touched skin under `skin.maxTemp` (or a `skin.contact` class): the interior grows pads and ribs that carry heat to the skin and spread it. Enclosed air conducts (still air in gaps of a few mm), the outside loses heat by natural convection and radiation, and vents the exterior already has carry heat by stack flow. Pair it with `skin`; `switch` and `feel` blocks in the same study are designed together with it. A study with a cooling block needs no supports or load cases. `run` ignores it. |
| `pattern` | Optional circular pattern: `{type: "circular", axis: "z", count: 6, center: [x, y, z]}` makes `count` identical sectors round the axis (a hub, a turret). |
| `process` | Optional: `"fdm"`, `"sls"`, `"mjf"`, `"sla"`, `"dlp"`, `"volumetric"`, `"lpbf"` (powder-bed metal), or `{type, buildDirection, interlayer, stiffnessAcrossLayers, shearAcrossLayers, anisotropic (false \| true \| "bond"), minFeature, overhangs, escapeHole, holeBias, holeBiasAcross, holeTolerance}`. `holeBias`/`holeTolerance` are a printer's measured hole error (as-built minus drawn diameter, and its +- scatter), replacing the per-process defaults in `fits.py`; `holeBiasAcross` is the bias of holes across the layers (default `holeBias`). The calibration kit's H-XY / H-Z go/no-go coupons measure them with a drill bit, and a calibrated card's values apply to studies on that card. `buildDirection` is `+x` … `-z`, a vector `[x, y, z]`, or `"auto"`. Sets a minimum member, overhang control (FDM), layered stiffness and the layer-bond check. SLS, MJF, SLA and DLP parts also get `report.process` (processcheck.py): walls, trapped powder or resin, warp-prone panels, resin supports, peel area and suction cups. |
| `slicer` | FDM: slice each outcome headless (PrusaSlicer) for print time, filament and support (report 'slicer'); optionally grade infill by stress (report 'graded', <name>-graded.3mf). |
| `buildSim` | Simulate the build of the delivered part (report 'buildSim'): layer-by-layer inherent-strain residual stress and distortion for lpbf (validated on NIST AM-Bench 2018), fdm warp and bed peel (ABS/ASA/PETG...), sls/mjf differential shrink; optionally a pre-distorted STL. |
| `durability` | Optional `{temperature, safetyFactor, constrain, preloadHours, fatigueStrength, fatigueSlope, creepRatio, creepExponent}`: the service temperature (default 23 C), the fatigue/creep safety factor target (default 1.5), whether the safety-factor search sizes for it (default false), how long fasteners hold preload (default 8760 h), and overrides for the material's durability data. See `durability.py` for sources. |
| `lattice` | Optional: also fill the best outcome with a stress-graded TPMS lattice, `{type: "gyroid"\|"diamond"\|"schwarz-p", cell, skin, minWall, maxWall, solidAbove, safetyFactor}`. `skin: 0` leaves it open so powder or resin drains. |
| `multiMaterial` | Multi-material topology optimization (multimat.py): the optimizer places each material as well as the topology, for multi-material FDM (Bambu AMS, Prusa MMU/XL, IDEX) or jetting. Delivers one body per material with shared interfaces, an STL each and a multi-material 3MF. |
| `expect` | Eval-only pass criteria (loadpath.evals). |
| `assets` | Eval-only: geometry kept out of this repository (a product's own CAD), read from the directory the environment variable `env` names; the case is skipped without it. |

Shapes: `box` (`min`/`max` or `center`/`size`), `cylinder` (`p0`/`p1` or
`center`/`axis`/`length`, with `r` and optional `rInner` for a tube), `sphere`,
and `mesh` (a closed STL by `path`, relative to the study file, or inline as
`stlBase64`).

A load or support on a keep-out means "through the material lining it", which
is how a shaft pushes on a bore or a bolt holds a hole. Loads take a `force`
(N) and/or a `moment` (N·mm, about the region's centroid: a motor's torque);
a carried `mass` (kg, with `dynamic`, `gravity` and optional `at`, its centre
in mm) becomes its weight along gravity and that weight's moment about the
region; `"distribution": "bearing"` spreads a force over the half of a bore it pushes
on, as a shaft does: square to the wall, and in the optimizer and the checks as a rigid ring
that only pushes and keeps the bore round (insert.py; with a direction of "any", per direction); `"mate": "-z"` says the load comes through a stiff
body that way, so its region is room for contact and not a plate to fill (mate.py). Supports take `"fix": "pin"` on a cylinder for a joint
that turns: held radially and axially, free to rotate.

A **pressure** acts in a keep-out, the fluid's volume:
`{"region": "plenum", "pressure": 0.25}` is 2.5 bar gauge (MPa; negative is a
vacuum) on every wall lining it, normal to the wall. The keep-out keeps a
`wall` (default `minMember`) that is pinned solid, so the pressure boundary
cannot be optimized open and the load does not depend on the design; the
optimizer then puts material behind the wall where it stiffens it: ribs.
A sealed cavity's pressure balances on itself, so a study whose only loads
are pressures needs no `supports` (it is held by a statically determinate
3-2-1 support that takes no load); an open duct's or a flanged housing's
needs them where the part is held, because the thrust on its open ends goes
there. The report's `deflection` for a pressure-only case is the most any
wetted wall bulges. Checked against Lamé (tests/test_pressure.py): a thick
sphere reads 5-7% over the exact bore stress and 6-9% over its bulge; a
closed thin cylinder (3.7 cells through the wall) 8-11% over the hoop
stress. Verification resolves the thinnest wall or skin with four cells (up
to 400,000 cells): a wall voxelizes to a whole number of cells, and at two
or three a 2 mm plenum wall read 2.4 mm and 30% under its bending stress; at
four, the flat wall of a 90 x 60 mm plenum reads the clamped-plate centre
stress (50 MPa at 2.5 bar). Walls under two optimization cells are warned
about. The tetrahedral cross-check does not apply pressure yet.

## Reading the report

- `safetyFactor` is the material strength over the peak von Mises stress,
  worst case. Stress within one optimization cell of where a load or support
  is applied is left out of the peak (`contactBand`): an idealized load
  produces stress there that belongs to the idealization, not the part. The
  analysis is linear and the material numbers are typical datasheet values;
  printed parts are weaker across layers. Treat it as an engineering estimate
  for comparing designs and catching an undersized part, not a certification.
  No safety factor from loadpath has yet been compared with a load test.
- `keepOutIntrusion` and `preserveMissing` are mm³ from exact booleans and
  should be zero to rounding.
- `p5Member` is the 5th-percentile member thickness on the medial ridge.
- `fits` (fitted bores, every bore once a process is given): per hole the
  `fit`, `mate` diameter, `window` it must print to, `designed` (the hole in
  the file), `measured` (the largest pin the delivered mesh's hole passes,
  slice by slice, so a coarse tessellation counts), `asBuilt` (the band it
  prints to: measured plus the process's hole bias, +- its scatter),
  `clearanceAsBuilt`, `verdict` (`holds`, `tune`: a tuned printer holds it,
  `ream`/`machine`: finish to the window, `not-walled`) and an
  `instruction` line. The bias and scatter defaults are design-guide
  ranges, not a measurement of your machine; `process.holeBias` takes one
  (`loadpath calibrate kit` prints a go/no-go hole ladder that measures it
  with a drill bit).
- `print` (layered processes): `supportVolume`/`supportArea` a slicer would
  add, `bridges` and `maxBridgeSpan`, `islands` (starts in mid-air),
  `bed` (`contactArea`, `feet`, `smallestFoot`, `comMargin` = how far the
  centre of mass sits inside the contact, `aspect`), and `warnings`.
- `durability` (when a case has `cycles` or `hours`, or the study has a
  `durability` block): per case the fatigue `life` and Miner `damage`
  (and `interlayerLife` across layers), or the `ruptureStrength`,
  `creepRatio` and `creepDeflection` of a held load; `fatigueSafetyFactor`
  (the factor on the cyclic loads that uses up the life), `creepSafetyFactor`,
  their minimum `safetyFactor`, `fatigueLimitedBy`, `joints` (each fastener's
  `preloadRetention` and head `bearingSafetyFactor`), the material data used
  with its source and quality, and `warnings`.
- `python -m loadpath orient part.stl [--study s.json] [--3mf part.3mf]`
  ranks build orientations of any mesh (the axes and its own flat faces) by
  layer-bond safety under the study's loads, support and bed risk.

## Evals

`python -m loadpath.evals.run --out evals-out/` runs 15 parts with hard
requirements (robot-arm links, brackets, a motor mount, a bell crank, a
hook printed without support, the MBB beam, a metal heat exchanger) and
scores the delivered meshes. Exit code is the number of failing cases. Run
it after any change to the solver. Results and the case list are in
[docs/case-studies/evals.md](../docs/case-studies/evals.md).

- `--tier coarse` runs every case on a coarse grid with a short search and no
  fine-grid confirm: a smoke run for each push, compared against a coarse
  baseline (`--baseline old/scorecard.json --gate regressions`).
- Every case also gets a Pareto score (`pareto.py`): `massAtTarget`, the
  mass the outcomes' mass/SF front needs at the target SF, which moves when
  a part gets lighter at the same SF and pass/fail does not.
- `--corpus 8` (or `100:108`) adds generated cases (`corpus.py`): links,
  brackets and three-point mounts from a seed, so a fix tuned on the
  hand-written cases is also tried on parts nobody tuned on.
- `--critic anthropic|agent` renders interface close-ups of each pick and
  has a vision model file findings (creases, sawn faces, blocked seats,
  knife edges) as metrics (`loadpath/critic.py`). `agent` writes a request
  for the agent running the evals to answer by looking at the images;
  `python -m loadpath.critic score evals-out/` folds the answers in.

## License

MIT.

## Limits

See [docs/VALIDATION.md](../docs/VALIDATION.md) for the evidence behind each
model.

- Linear elastic, small deflection. Printed layers are modelled as
  transversely isotropic stiffness plus a tension-across-layers strength
  check; interlayer shear is not checked separately. Buckling is in
  nonlinear.py; no contact.
- Fatigue and creep are estimates: one published design curve for printed
  PLA, scaled by strength for PETG, ABS and ASA; rough values for TPU,
  resins and metals; creep from typical creep-modulus data, warmed through
  the modulus-retention tables. No frequency (self-heating), moisture or
  variable-amplitude counting beyond Miner's rule.
- Overhang control is the 45° stencil on the voxel grid; off-axis directions
  use the 26-neighbour cells within 45° of straight down, which is coarser.
  Bridges are recognized by the print check, not designed for.
- Peak stress from a voxel model is refined at hotspots and carries a 1.15
  allowance in the safety factor; it lands within about ±13% of the
  textbook plate-with-hole value in the tests.
- Material cards are datasheet values until calibrated: `loadpath calibrate
  kit` prints coupons, `loadpath calibrate fit` turns their measurements into
  a card for your printer (calibration.py, docs/CALIBRATION.md); a saved card
  is usable by name as the study's material.
- Pure Python and SciPy. A 40,000-cell study with two load cases takes a few
  minutes on a laptop core; a safety-factor search runs several of those.
