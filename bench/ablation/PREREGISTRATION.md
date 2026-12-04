# Ablation: which agent-facing text earns its context window

Written and committed before any replicate ran (2026-12-04). Harness: `run.py`, `grade.py`, `conditions.py` in this folder.

## Conditions (clean one-commit trees from the same code commit; only text differs)

- **A, full**: every markdown file in the repo (root AGENTS.md, README, docs/, loadpath/README.md, loadpath/SKILL.md, both skills, per-folder READMEs).
- **B, domain only**: AGENTS.md, README.md, docs/agents.md, loadpath/SKILL.md, loadpath/README.md, skills/loadpath. Nothing else.
- **C, minimal root**: AGENTS.md (+ CLAUDE.md, which only imports it). No other markdown, no skills, so `loadpath_guide` has nothing to serve.

Text in code (docstrings, tool descriptions, schema descriptions, lint messages) is identical in all three: it is code, not the text under test.

## Tasks (same prompt in every condition)

- **D, change the repo** (agent runs in a checkout of its condition): add friction-slip to `jointcap.joint_capacity`, a real commit with the feature removed from the tree. Rubric (10): 6 automated (7 hidden probes + 3 existing test files, each equally weighted: 6 x passed / 10) + 4 judge.
- **U, use the library** (agent runs in an empty folder; loadpath installed from its condition's tree, the tree loaded as a Claude plugin so skills are discoverable): brief `cast-arm-bracket-a356` from `loadpath/evals/briefs`, scored by the repo's own scorer under the gold study. Rubric (10): 6 automated (6 x (1 - failed checks / 8), 0 if no part.stl) + 4 judge.
  For U, A and B ship the same text the agent can reach (docs/ is not in the package), so A vs B is a noise control.

Judge items (1 point each, from a rubric the judge sees; D: reuses existing helpers and conventions; tests added and meaningful; change scoped with no unrelated edits or doc bloat; edge cases and units right. U: assumptions stated and defensible in the study; physics-driven (no hand-modelled geometry, loads and supports as the brief says); casting/draft/interfaces modelled as asked; no limit or check relaxed to get a pass).

## Replicates

3 fresh isolated replicates per condition per task (18 runs), `claude -p --model sonnet`, parent-session memory/context env removed, `--setting-sources project`, strict MCP config, tools Read Write Edit Glob Grep Bash (+ mcp__loadpath and Monitor in U), D max 80 turns / 40 min, U harness defaults (150 turns, 90 min, resumes). Run directories carry random ids; the id-to-condition key is held by the harness, not in the run folder.

## Grading

Automated probes and the repo scorer run on the finished artifacts. The judge is a different model (`claude -p --model opus`) and sees only the task text, a rubric, and the blinded artifacts: D, the `git diff` against the snapshot with branch/SHA/notes stripped; U, study.json plus the scorer's numeric result (no transcript, no final message, no turn counts). Each artifact is judged once, order shuffled.

Transcripts are audited for leaks: files actually opened (Read paths, shell commands that print a file, MCP guide calls, Skill calls) versus text merely present; any open of another condition's tree, the real repo checkout, project memory or `/mnt/project-files` voids that run (re-run once).

## Prune rule (fixed now)

Score per run is 0-10 per task. A condition's score for a task is the **median of its 3 replicates**; its total is the sum over the two tasks (0-20).

1. Start with C. Keep **B** over C only if total(B) - total(C) >= **2**.
2. Keep **A** over the smaller kept set only if total(A) - total(smaller) >= **2**.
3. If the 3 replicates of a condition on a task span (max - min) > 4 points on average, the comparison is inconclusive and the smaller set wins.
4. Scope of deletion. The rule governs **instruction text**: AGENTS.md, loadpath/CONTEXT.md, loadpath/SKILL.md and its plugin copy, the skills, docs/agents.md and the guide sections of loadpath/README.md. If A is not kept over B, A-only instruction text goes; if B is not kept over C, B-only instruction text goes, except text a code path serves (the `loadpath_guide` topics read `loadpath/SKILL.md`, `loadpath/README.md` and the docs skill, so they stay while the tool exists). Within a kept set, an instruction file opened in none of that set's runs is reported as never opened and trimmed to what a check cannot hold. **Records and reference are not instructions and are not judged by this experiment**: dated logs and results (SPEED-LOG, GENERAL-DESIGN, BENCHMARKS, VALIDATION, assumption-audit, NTOP-PARITY, case studies, GALLERY, baselines and held-out READMEs), tested tutorials (docs/tutorials, held by tests/test_tutorials.py) and per-feature reference docs. They stay unless the claim audit shows they restate code, because two tasks cannot show that a human or an outside agent browsing GitHub never needs them.
5. If a larger set scores >= 2 below a smaller one, that is "hurt": the extra text is deleted regardless.
6. A failure that recurs in 2 or more replicates becomes a test or lint, not new prose.

Limits: two tasks and three replicates measure these tasks, not all uses; text a one-off task never needs (calibration, antenna, wiring) can only be judged by "never opened", so rule 4 is the only deletion it gets.
