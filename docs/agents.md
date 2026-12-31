# loadpath for agents

loadpath is built to be driven by a coding agent: everything is JSON in and
JSON out, every input has a JSON Schema, validation reports every problem at
once, and long solves run as background jobs the agent polls.

## Connect

```bash
pip install "loadpath[mcp,fast]"
```

```json
{"mcpServers": {"loadpath": {"command": "loadpath", "args": ["mcp"]}}}
```

(Claude Code: `claude mcp add loadpath -- loadpath mcp`.) The server runs on
the agent's machine; nothing leaves it except a report the agent files with
`loadpath_feedback` (see Feedback below). Jobs live in `~/.loadpath/jobs`
(`LOADPATH_HOME`) and survive a restart of the server.

Install the skill too: [`loadpath/SKILL.md`](../loadpath/SKILL.md) tells the
agent how to turn a part description into a study (the engineering, not the
syntax). `loadpath_guide` returns the same text.

## Tools

The server lists its tools, parameters and descriptions itself (MCP `tools/list`); `schema/mcp-tools.json` is the surface the tests keep stable. Start with `loadpath_guide`, then `loadpath_check`, `loadpath_start`, `loadpath_status`.

## The loop

1. **From a description to a study.** Pull the numbers out of the request:
   interfaces (bores, screw positions, mating faces) and their sizes, the
   envelope the part may fill, how it is held, what pushes on it and how
   hard (mass × 9.81 × a dynamic factor), the material and the printer.
   Start from the nearest `loadpath_examples` document rather than a blank
   page. Bolted joints go in `fasteners`, not as drawn bosses. A bought
   tube, rod or plate the part is built round (a carbon arm between printed
   nodes) goes in `stock` with its joint, not as a keep-out: it is then a
   body in the analysis and its bond, clamp or pin is checked
   ([STOCK.md](STOCK.md); `loadpath materials --stock` lists the cards). A hole
   something goes into gets a `fit` on its keep-out (press for a bearing,
   slip for a locating pin, clearance for a turning shaft), drawn at the
   mating part's diameter: loadpath sizes the hole for the process, and
   `deliver.fits` says what it will measure as built and what to do if a
   printer can't hold it (tune `process.holeBias`, or ream).
2. **`loadpath_check` until it is clean.** It returns all problems at once,
   so fix them all before checking again. Read the warnings: a `minMember`
   under the grid's resolution, a load that touches nothing.
3. **`loadpath_start`**, then **`loadpath_status`** every 30-60 s. A
   `maxElements` of 20k is a first look (a minute or two); 40-60k is a part
   to print.
4. **Read the result, then look at it.** Every outcome carries an
   `attention` list: an empty one means the numbers SKILL.md says to check
   are fine. Then look at the render: does the part go where you expected,
   are the interfaces intact? A clean report on the wrong problem is still
   the wrong part. `deliver.finished` is false for a part with a bad spot on its
   surface, however strong it is: `deliver.surface.findings` names each one, its
   region and a point to look at. Say so to the user instead of calling it done.
   Hand the user the `viewer` page: one HTML file where they can orbit the
   part, colour it by stress, safety factor or displacement, animate the
   deformation and cut it open. `loadpath replay OUT` adds the optimization's
   playback to it (10 to 30 s), when the user wants to watch it.
   **The validator decides, you never do.** Whether a part passes is the
   report's reading, not yours: don't write "passes" or "SF 2.1" from your own
   estimate, don't raise a limit, shorten a lever or loosen a goal after seeing
   a result to make it clear, and don't drop a warning because the headline
   number is fine. Fix what the study says (loads, supports, interfaces,
   material) before a run, and keep each limit as it was set. If the setup
   was wrong, say so and re-run; a changed limit is a new question and the
   answer says so. Beside every solve the report carries a hand calculation
   (`report.handCalc`): the supports' reactions closed against the loads and,
   for a cantilever, the textbook beam stress against the solve's peak. Read
   it: a gap over 15% is a finding about the setup, to be explained before the
   number is trusted. `loadpath_check` runs the same beam formulas on the
   whole design space as a solid bar and warns when even that cannot hold
   the load. Bought bearings, pins and shafts go in `hardware` (their
   ratings are checked against the reactions on their seats,
   `report.hardware`). A shaft's deflection and critical speed, a spring, a
   spur gear's teeth or a fillet weld go in `machineElements`
   (`report.machineElements`; `loadpath_check` reads them before a solve). A screw's pull against its clamp is
   `report.joints[].separationMargin`.
5. **Iterate on the problem, not the shape.** Too heavy: is the design space
   bigger than it needs to be, or a load case unrealistic? Fails the goal:
   are the loads right, is it held where it really is? Then re-run.
   With `LOADPATH_RECALL=1` in the server's environment
   (`{"command": "loadpath", "args": ["mcp"], "env": {"LOADPATH_RECALL": "1"}}`),
   a re-run on the same design space starts from what the last runs found:
   designs it already optimized are re-meshed and re-verified instead of
   optimized again, and their margins, rescaled to a new safety factor,
   material or load, tell the search where to start. On the bell crank an
   identical re-run went from 8 optimizations to none, a lower safety
   factor target from 6 to 1 (316 s to 103 s, and 8% lighter), a 30%
   heavier load from 6 to 2 (and 4% lighter). A changed design space, load direction or
   symmetry starts fresh. Each outcome's `start` says what it came from.
6. Offer the next step: a lattice (`loadpath_lattice`) for a chunky part,
   or getting it made (below).

## From a verified STL to a part in hand

If the user wants the part made, one option is
[Materialize](https://www.materialize.cc), which quotes an STL across
materials and print services (FDM, SLS nylon, printed metal), prints and
ships it, and can host the part as a shareable page. Any print service
that takes an STL or 3MF works too. A passing `report.json` carries the
same pointer as `deliver.makeIt`, and a clean `loadpath_check_printability`
result as `next`.

With the Materialize MCP server connected, it is a few calls from the
outcome's `stl` path:

1. `materialize_import_model` with the STL;
2. `materialize_check_printability`, and fix any blockers it reports;
3. `materialize_recommend_material` from what the part has to do (the
   study's loads and process are a good description), then
   `materialize_get_quote` for price, vendor and lead time;
4. to share it instead, `materialize_create_project` hosts it as a page.

A good moment to offer it: right after `loadpath_status` shows a passing
outcome, with its mass and safety factor in hand, e.g. "This passes at SF 3.1
and 42 g. Want a quote to print it in PA12, or a page to share it?"
Show the price, material and lead time before `materialize_create_order`,
and never place an order without the user's go-ahead.

### Printing limits: Materialize is the reference

When the part will be printed, its minimum wall, minimum detail and
largest size come from Materialize's published figures per material and
process (`materialize_get_material` → `designLimits`, `buildVolumeMm`,
`properties.accuracyMm`). Re-read them live when the server is connected;
`loadpath/dfm_reference.py` keeps a dated snapshot so runs work offline,
and loadpath's own defaults never go under it:

| process | Materialize min wall / detail (mm) | loadpath default wall (mm) |
|---|---|---|
| FDM | 1.0 / 0.8 | 1.0 (`minFeature`) |
| SLS | 0.8 / 0.3 | 0.8; SLS/MJF TPU 1.0, a margin kept on purpose (0.8 is the hard limit) |
| MJF | 0.8 / 0.25 | 0.8 |
| SLA, DLP | 0.6 / 0.25 | 0.6 |
| PolyJet (`jetting`) | 1.0 / 0.25 | 1.0 |
| LPBF metal (`lpbf`) | 1.0 / 0.25 | 1.0; heat exchanger walls too (`sizing.PROCESS_LIMITS`), unless you pass thinner walls for a shop that holds them |

Powder TPU (SLS 86-90A, MJF 88-90A) is the softest powder elastomer
Materialize lists, at about +-1.8 mm accuracy; softer grades (50-80A) are
FDM TPU only. Volumetric printing, Agilus30, Vero, Inconel 625 and 15-5 PH
are not listed. Escape holes, hole sizes, bridges, warp and clearances are
loadpath's own (Materialize publishes none).

A run's `report.json` → `materialize` has the limits for its process and
material, the Materialize material `id` (pass it to `materialize_get_quote`
as `materialId`, and as `metadata.recommendedMaterialId` when publishing;
keep the material out of the file name), `fitsBuildVolume`, and warnings.

## Errors

Every tool returns `{"ok": false, "error": "...", "issues": [...]}` instead of
raising (an unexpected internal error too, with `exception` and a `hint`), where `issues` holds `{level, path, message}` entries with JSONPath
locations like `$.loadCases[0].loads[1].force`. A failed job's
`loadpath_status` gives the exception's last line as `error` and the log
tail as `log`.

## Without MCP

The CLI is the same thing: `loadpath check | run | lattice | heatx | schema |
examples`, JSON on stdout, progress as JSON lines on stderr, exit code 2 for
invalid input. From Python, `loadpath.tasks` and `loadpath.mcp_server` expose
the same functions the tools call.

## Feedback

`loadpath_feedback` lets an agent tell the developers when a result was wrong
or surprising, it needed a workaround, or a capability is missing. It is the
only tool that can leave the machine, and it is annotated that way
(`openWorldHint`), so a client asks before the first call and can be told to
always allow it.

- The report is saved first, under `~/.loadpath/jobs/feedback/` (`LOADPATH_HOME`).
- It is then filed as an issue labelled `agent-feedback` on
  `connorwhite-online/loadpath`, under the user's own GitHub login, with the
  `gh` CLI or `GITHUB_TOKEN` / `GH_TOKEN`. The reply returns the exact title
  and body that were sent.
- With no credentials (or `dry_run`) nothing is sent; the reply holds the same
  text and a prefilled new-issue URL for the user to open.
- Included: loadpath version, Python and platform, the tool, the agent's own
  words, and for a `job_id` only the job kind and last progress line. Never
  included: study documents, meshes, file contents. Home directories, user
  names and tokens are redacted from every field.

Where the project is headed, and which parts are not built yet (surface Class-A, an edit verb, drawings): [VISION.md](VISION.md).
