# Vision and gaps (2027-01-02)

Where loadpath is trying to go and what is built. Status lines say what is built; a plan is labelled as one.
Surfacing numbers come from [RESURFACE.md](RESURFACE.md), [CLASS-A.md](CLASS-A.md) and [REBUILD.md](REBUILD.md);
read those for the method and the conditions. What to work on next, area by area, is in [NEXT.md](NEXT.md).

## The aim

An agent-driven design kernel for any manufactured part, printed, milled, cast or moulded: a declarative spec goes
in, an engineered and checked part comes out, and an agent can then change it by small edits. B-rep interfaces stay
exact, fields fill in between, and the checks run on every build.

## What the library covers

Surfacing is one area among these, not the aim of the whole:

- **Loads to shape.** Topology and lattice design from loads, material and process, with exact interfaces, keep-outs
  and bolt seats, checked by a second analysis on the delivered mesh.
- **Strength and movement.** Static, fatigue, creep, buckling, impact and warp checks; mechanisms, contact, snap fits
  and hinges by strain.
- **Enclosures and interiors.** Exteriors kept, interiors designed around real boards and components, with fit and
  assembly checks ([FIT.md](FIT.md)), split shells, feel and foam, cables and wires.
- **Heat and flow.** Cooling, heat exchangers, ducts and external flow.
- **Antennas and electronics.** FDTD antennas in their shells, KiCad boards and routing.
- **Assemblies.** Motion, stock members, joints and fasteners, tolerance stacks, nesting.
- **Manufacturing for any process.** Printing, milling, casting, moulding and sheet metal, with process rules
  checked on the part; drawings and STEP a shop can build from.
- **Editing designs.** A change to a load, material or field returns the part with a diff of what changed, warm
  started from the last design.
- **Surfacing.** Smooth, tangent-continuous generated surfaces and STEP export, and the harder case of resurfacing
  imported or scanned meshes (below).

## Gaps in the kernel

Not more tools. In order of weight:

- **Proof against measurements.** Predicted-against-measured rows come from published tests first
  ([VALIDATION-DATA.md](VALIDATION-DATA.md)); calibration coupons ([CALIBRATION.md](CALIBRATION.md)) are an optional
  extra. Matching a measurement beats any new feature.
- **One evaluation suite.** Real designer parts with ground truth, graded the same way for surfacing, strength, fit
  and printability, run on every commit. Today each area has its own small set, and the surfacing bench is synthetic
  with assumed lump sizes. This is the gap that makes the others measurable.
- **Editability.** An output that survives change: move a hole 3 mm, change a material, stretch 10%, and get the
  same features and faces back, with stable references for assemblies and drawings. Built: `loadpath edit` / MCP `loadpath_edit` (`rebuild` / `loadpath_rebuild` stay as
  deprecated aliases): a change to a load, material or study field returns the part with noop, keep or step, a
  diff of what changed ([REBUILD.md](REBUILD.md)), and STEP faces named from the study's region ids that survive
  an edit; moved features start warm from the previous design. In progress: local surface refit (re-fit the few faces a handle
  touches, not the whole run; `edit` routes `handles` to it). The tool decides how much to recompute, gates run
  every time, and an edit reports what changed so it cannot drift silently from a cold run. Not built: stable
  IDs beyond named faces, for assemblies and drawings.
- **Drawings and tolerances.** Fits, GD&T and dimensions a shop can build from. Not built.
- **Speed.** Most runs take minutes; agents iterate in seconds. See [SPEED-LOG.md](development-notes/SPEED-LOG.md).

## How ground truth is acquired

1. **Free designer CAD** (Flipper One, Framework 16, Voron, SO-ARM, OpenArm STEP): real mechanical and Class-A-ish
   references. Check each licence; the Voron CAD is GPLv3.
2. **Self-made answer keys for surfacing:** take a clean STEP, render concept views, run them through a generator,
   grade `resurface` against the original STEP.
3. **Prints we own:** calibration coupons broken on a cheap rig (luggage scale or hanging weight), photographed and
   logged.
4. **Published test data:** measured strength of printed brackets and lattices ([VALIDATION.md](VALIDATION.md)).
5. **Paid, only if needed:** a university or makerspace tensile tester, or licensed datasets for internal use.

Rules: never tune on the held-out benchmark; record each source's licence and provenance next to its data.

## Surfacing: resurfacing imported and scanned meshes

`loadpath resurface` turns a generated or scanned mesh into a watertight, mirror-exact, tangent-continuous STEP;
closed bench products come out about 0.12-0.17 mm from their truth. Class-A (highlight ripple) is not reached yet on
cars or most bench faces, and soft products are the nearer case. The measured numbers, what a perfect result needs,
the approaches tried and the drawn-sections result are in [RESURFACING-STATUS.md](RESURFACING-STATUS.md).
