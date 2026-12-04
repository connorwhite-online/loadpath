# loadpath: context for whoever picks this up

loadpath is an open-source, agent-native generative
design library: topology optimization for printed parts, driven by
constraints, keep-outs and loads, with its own verification and an eval loop.
It is published at https://github.com/connorwhite-online/loadpath (MIT).
It started inside another project's CAD service and now lives in this
repository.

## The goal

Parity with Fusion 360's generative design or better, open source, driven by
agents (MCP, CLI, JSON studies). The north star for capability and finish is
**nTop**: implicit (field) modelling, smooth blends, field-driven lattices,
and later thermal / heat-exchanger design. Parts are almost always 3D printed:
optimize for the hobbyist (FDM) without locking out SLS, MJF, resin or
volumetric printing.

## The test subject

Most hand-written eval cases are links of an open-source 6-axis printed robot
arm (examples/robot-arm/): real interfaces (servo cradles, horn hubs,
cycloidal-drive sockets with driver access) and loads derived from its URDF.
A procedurally generated corpus (loadpath/evals/corpus.py) keeps tuning from
fitting those parts alone. What goes wrong on a real part becomes an eval
metric.

## Architecture

One module per capability under `loadpath/`; each module's docstring says what
it is for and what it was checked against. `python -m loadpath.modules` lists
them, `python -m loadpath.modules fem mg` prints the full docstrings, and
tests/test_doc_claims.py fails a module without one. The CLI's subcommands are
`python -m loadpath --help`; the MCP tools are listed (generated) in
docs/agents.md; every input document has a JSON Schema
(`python -m loadpath schema study`, field table in README.md).

## How to run things

```bash
pip install -e ".[render,mcp,crosscheck]"         # from the repo root: numpy scipy pyamg scikit-image trimesh manifold3d (+ matplotlib, mcp, gmsh)
python3 tests/test_loadpath.py                  # crosscheck test skips without gmsh
python3 tests/test_nonlinear.py                 # elastica, Euler, post-buckling, ~2 min
python3 tests/test_impact.py                    # crush, impact grading, limit load, modal, isolators, ~40 s
python -m loadpath check study.json             # validate a study
python -m loadpath run study.json --out out/    # optimize
python -m loadpath.evals.run --jobs auto --out /tmp/evals   # full suite; auto = as many cases as fit in memory
python -m loadpath.evals.run --tier coarse --corpus 6 --baseline loadpath/evals/baselines/coarse.json \
    --gate regressions --out /tmp/coarse                 # smoke tier for every push, ~7 min on 4 cores
python tests/test_evals.py                      # pareto, tiers, corpus, critic
python -m loadpath mcp                          # local MCP server
```


Python API worth knowing: `run_study`, `verify_part(..., fields=True)`,
`crosscheck(study, mesh, size=1.5)`, `render_interfaces(mesh, study, path)`,
`render_stress(mesh, fields, path, strength, safety_factor=2)`,
`optimize_mechanism(domain, nu, MechanismOptions(...))`.

## Lessons that cost something to learn

- **Look closely.** Whole-part renders and SF numbers missed sawn-off faces,
  hard creases at bosses and material over bolt seats; a reviewer found them by
  zooming in. Run `render_interfaces` on every delivered part and turn each
  finding into a metric.
- **Grid-dependent stress**: the voxel check reads SF differently at different
  resolutions; the fine-grid confirm and the tet cross-check exist because of
  it. The cross-check says the voxel solver is ~30% conservative on the yoke.
- **Mechanism framing matters**: "curl as far as possible" gives a leaf spring.
- **Run the eval suite after any reconstruction or boundary change.** Finish
  fixes that looked right on the arm thinned plates and starved support faces on
  other cases; only the suite showed it. Results move a little run to run
  (the search path depends on outcomes), so judge a change on the whole table.


## Open problems

Current gaps and their evidence are tracked in docs/VALIDATION.md (what each
model has been checked against), docs/assumption-audit.md (assumptions
still standing) and docs/PHYSICS.md (the physics lens: every default,
boundary condition and check held against what happens to a real part,
with the ranked list of what is still a convenience), and docs/NTOP-PARITY.md holds the whole library against
nTop's block reference. Physical validation of printed parts is the largest one.
