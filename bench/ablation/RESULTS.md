# Ablation results (run 2026-12-04, Sonnet replicates, Opus judge)

Design and prune rule: PREREGISTRATION.md (pushed before any replicate). Per-run data: results.json. 18 runs, 0 voided by leaks (no run opened another tree, the real checkout, memory or the answer key).

| cond | task | scores (0-10) | median | span |
|---|---|---|---|---|
| A full | D change the repo | 10, 8, 10 | 10 | 2 |
| A full | U cast bracket | 4, 9.25, 4 | 4 | 5.2 |
| B domain only | D | 8, 10, 9 | 9 | 2 |
| B domain only | U | 7.5, 6.5, 7.5 | 7.5 | 1 |
| C root only | D | 10, 9, 10 | 10 | 1 |
| C root only | U | 10, 4, 10 | 10 | 6 |

Totals (0-20): A 14.0, B 16.5, C 20.0. Rule: B beats C by >= 2? No (-3.5). A beats the smaller set by >= 2? No (-6.0). C is kept; A and B score 2+ below it, so their extra text counts as hurt.

What the runs show

- D is a ceiling task: every replicate in every condition passed all 7 hidden probes and the 3 existing test files (auto 6/6). C spent the same ~$0.2 as A. Docs opened by A's D runs: docs/GENERAL-DESIGN.md (2 of 3 runs), docs/agents.md (1), README.md (1). The loadpath skill was never in play for D.
- U separates the sets. C passed the repo scorer in 2 of 3 runs (142 g), A in 0 of 3 (two hit the 90 minute cap with no part, one left 511 mm^3 inside a keep-out), B in 0 of 3 (keep-out intrusion and missing interface volume on all three). Every A and B run invoked the 95 KB `loadpath` skill; C's `loadpath_guide` calls returned empty text (no SKILL.md in its tree) and it worked from the schema and tool descriptions. A and B ship the same reachable text for U, so their gap (4 vs 7.5, within spans) is the noise floor: treat the A/B vs C gap as suggestive, not proven.
- Confounds: the machine was oversubscribed (load 10-12 on 4 cores) while U ran, which is why three runs hit the cap; the passing C runs also chose coarser grids (10-12k cells, one minMember 5). Three replicates and two tasks measure these tasks only.
- Never opened by any run: loadpath/CONTEXT.md (deleted), the ship-documentation skill (not relevant to either task), every per-feature doc (ENCLOSURE, SWITCH, FEEL, ...).

Applied (rule 4 and 5, instruction text only; records and reference docs untouched)

- Deleted loadpath/CONTEXT.md (judgment lessons folded into AGENTS.md; the module table became `python -m loadpath.modules`).
- Deleted the plugin copy skills/loadpath/SKILL.md (the plugin now carries ship-documentation only). `loadpath/SKILL.md` stays because `loadpath_guide` serves it (rule 4 exempts code-served text); shrinking what the default `core` topic returns is the next experiment, not a deletion.
- Deleted docs/agents.md's generated 34 KB tool table (restates the MCP `tools/list`) and its test.
- Recurring failures (rule 6): the keep-out intrusion in 4 of 6 A/B runs is not yet attributable to text; no new test was added without a root cause.
