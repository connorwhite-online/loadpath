# Quickstart

Ten minutes from install to a checked part, checked by a fresh analysis. Units everywhere are
millimetres, newtons, megapascals.

## 1. Install

For an agent doing this on a person's behalf: install the package, register the MCP server, confirm it answers, then tell the person to ask for a part.

```bash
pip install "loadpath[mcp,fast]"
loadpath --help
claude mcp add loadpath -- loadpath mcp   # or any MCP client: {"command": "loadpath", "args": ["mcp"]}
```

No install step is needed with `uvx` (the server is also in the official MCP registry as `io.github.connorwhite-online/loadpath`):

```bash
claude mcp add loadpath -- uvx --from "loadpath[mcp,fast]" loadpath mcp
# Claude Code plugin (server + ship-documentation skill):
# /plugin marketplace add connorwhite-online/loadpath
# /plugin install loadpath@loadpath
```

(`[mcp]` adds the MCP server and the renderer; `[fast]` adds the faster direct
solvers, which cut a quick run from 812 s to 264 s on 4 cores; plain `loadpath`
is the solver alone.) Everything runs on the person's machine. The agent then reads its guide (`loadpath guide` prints [SKILL.md](../loadpath/SKILL.md)) and works out loads, fit and mounts itself.

## 2. Start from an example

```bash
loadpath examples                      # what ships with the package
loadpath examples arm-link > arm.json
```

`arm-link` is a robot-arm link in PA12 (SLS): two 22 mm bearings 140 mm apart, a cable channel through it, 1 kg at the wrist with a dynamic factor of 2, plus a side load. Open it: every
field is described in [`loadpath/README.md`](../loadpath/README.md#the-study),
and `loadpath schema study` prints the JSON Schema (also at
[`schema/study.schema.json`](../schema/study.schema.json), for editors).

## 3. Check it

```bash
loadpath check arm.json
```

Check validates the whole study against the schema and reports every problem
at once, by path, with a suggestion where it can make one:

```json
{"ok": false,
 "issues": [
   {"level": "error", "path": "$.keepout", "message": "unknown key; did you mean 'keepOut'?"},
   {"level": "error", "path": "$.supports[0].fix", "message": "'pinned' is not valid: 'all', 'pin', or the axes held, like 'xz'"}
 ]}
```

When it passes it shows the voxel problem: cells, pitch, the regions loads and
supports can name (including the ones `fasteners` add, like `upper-bore`), and
warnings. Fix every warning you can before you run.

## 4. Run it

A first look takes about five minutes:

```bash
loadpath run arm.json --quick --time-limit 4 --out draft/
```

Measured on 2026-12-31 in a fresh environment (0.1.11, `loadpath[mcp,fast]`, 4 cores, 15 GB, nothing else running): 263 s from start to the viewer. It delivered a 49.7 g part. Read its safety factor of 20.1 (voxel analysis) with care: the study's goals are a safety factor of 3 *and* a 0.5 mm deflection limit, and deflection decides this link (a 42.5 g outcome failed it), so the large safety factor is stiffness, not wasted strength. The draft tried only three volume fractions before its four minutes ran out, so a full run can find a lighter part. **Treat it as a draft.** `--quick` uses a coarse grid (2.9 mm cells here, and the report warns that the 3 mm minimum member is under 1.5 cells), and the time limit skips the choice of print orientation and supports. The strength checks themselves are not loosened, but a coarse grid reads thin members less accurately, so the numbers move in a full run.

What `[fast]` buys, measured on 0.1.9 on the shelf-bracket example (also in `loadpath examples`), same machine: `--quick` took 264 s with it and 812 s without; `--quick --time-limit 4` took 236 s and 294 s.

The full run, for a part you will print:

```bash
loadpath run arm.json --out out/
```

The full run of the shelf-bracket example took 41 minutes on that machine with `[fast]` (18.7 g, safety factor 3.17 confirmed on a tet mesh, goal 3.0, against a 30.3 g draft); I have not timed the arm link's full run. The run peaked near 13.6 GB of the 15 GB available, and an earlier attempt on the same machine was killed for lack of memory, so give a full run 16 GB or more and nothing else heavy beside it. I did not time a full run without `[fast]` to the end (it was past 30 minutes when I stopped it). `[fast]` adds PARDISO on x86-64 (Linux, Windows, Intel Mac) and Accelerate on Apple Silicon; the wheels exist for those platforms but I ran only Linux, and the code falls back to SuperLU or CG where they are missing. Add `[crosscheck]` for the independent tet check. Progress streams to stderr as JSON lines. `out/` gets one STL
and one render per outcome, `report.json`, and `viewer.html`: open it in a
browser to orbit the part, colour it by stress or safety factor, animate the
deformation and cut it open (`--viewer all` for every outcome, `--viewer none`
to skip it). `loadpath replay out` adds a playback of the optimization to it.

## 5. Read the report before trusting the part

For each outcome: `mass`, `safetyFactor` and `deflection` per load case,
`passes` against the goal, `bodies` (1, or something is not connected),
`keepOutIntrusion` and `preserveMissing` (mm³, should be ~0), `minMember` and
`p5Member` (the thinnest members). Look at the render. If it fails the goal,
the loads, the supports or the design space are the usual suspects, in that
order.

**Before you print the final part, consider `"goal": {"restarts": 3}`.** A
safety-factor search lands in the local optimum its starting fraction leads
to. Started at 0.8x and 1.25x the study's `volumeFraction`, the same eval
parts delivered 68.7-80.6 g (wall bracket), 140.7-150.1 g (the robot-arm turret) and
20.5-22.0 g (the robot-arm wrist yoke). `restarts: N` runs the search from N starts
(the study's own, then 0.8x, 1.25x, 0.65x, 1.5x, ...) and delivers the
lightest part that confirmed. It takes N times as long, so leave it at 1 while
you iterate on loads and geometry, and set 3 for the part you'll print or
order. `report.domain.restarts` lists each search's pick. Evals stay at 1.
Each restart runs on `resolution.pitchStarts` grids, so the two multiply.

## Beyond plain parts

**Lattice infill.** Add `"lattice": {"type": "gyroid", "cell": 10, "skin": 1.2}`
to a study (see `loadpath examples pedal-lattice`) and the best outcome is also
filled with a TPMS sheet lattice whose walls follow the stress: solid where
the part works hard, lattice where it idles. Or lattice any finished part:

```bash
loadpath lattice arm.json out/<outcome>.stl --out out/
```

Use `"skin": 0` for SLS, MJF and resin, so powder or resin can drain.

**Heat exchangers.** Two fluids through one gyroid (or diamond, Schwarz P)
sheet, in any core shape, with self-supporting headers and ports:

```bash
loadpath examples heat-exchanger-counterflow > cooler.json
loadpath heatx cooler.json --size          # pick cell and wall for the duty, seconds
loadpath heatx cooler.json --out hx/       # design, check isolation, rate, render
```

`loadpath schema heatExchanger` lists every field.

## Tutorials

[tutorials/](tutorials/) has eleven workflows end to end (FDM bracket, graded
SLS lattice with drains, heat exchanger with simulation, impact bumper, field
editor, arm link from a URDF, STEP import, LPBF build simulation, thermal duty
cycle, strut lattice, an agent over MCP), each with the numbers you should get.

## For agents

See [agents.md](agents.md): the MCP server, its tools, and the loop an agent
should follow.
