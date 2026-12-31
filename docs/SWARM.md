# Working on loadpath with many agents at once

For an agent (or person) picking up a piece of work cold, alongside others. Read [AGENTS.md](../AGENTS.md) for the
rules of the repo, [NEXT.md](NEXT.md) for what to work on, then this page for how not to trip over each other.
Written 2026-12-31 from what went wrong in one day of parallel pushes; every rule below has a reason.

## Pick a piece of work

1. Take a numbered item from NEXT.md ("Focus areas", F1 to F6, or an item under Speed, Performance or
   Toward a general kernel). Each names a **measure**, where to **start**, the **check** command and an **Eval:** line.
   If an item has no measure, writing one is the first piece of work.
2. **Claim it** so two agents do not do the same thing: `gh issue create --title "Claim: F2 whole-job memory" --label claim`
   (body: your plan in two lines). Close it when the work lands or you give up. Before claiming, list open claims
   (`gh issue list --label claim`) and pick something no one holds. A claim older than two days with no commits is free.
3. Keep a claim to one measurable change. Four small landed changes beat one large branch that conflicts.

## Evals: which to run

- The shared set is `python -m loadpath.evals.truth.run` (`--list` prints the case ids, `--tier fast` is the quick
  tier). What it covers, by industry, process and physics, is the table in [BENCHMARK-MODELS.md](BENCHMARK-MODELS.md).
  A case's fast-tier run time and memory are recorded with it: pick cases that fit your box (the cloud box has 14 GB;
  several cases have been killed by memory there).
- Whole-table runs: `python -m loadpath.evals.run` (22 cases, `--jobs 2`, `.[crosscheck]`). A change to
  reconstruction, boundaries or the search is judged on the whole table, not on the part you looked at.
- **Never tune on `loadpath/evals/heldout`.** Run it to report; do not read its failures to shape a fix.
- Real designer parts only, loads from physics (servo stall, rated thrust), never a guessed box.

## Land it

- Small commits straight to `main`: `git pull --rebase origin main`, run the tests nearest your change
  (`python3 -m pytest tests/test_X.py`), push. CI runs the rest.
- **Read the verdict, not the run.** A push replaces a run still waiting, so your commit's own run may show
  "cancelled". The commit status `tests / verdict` says whether it passed (it covers every commit since the last
  finished run): `gh api repos/connorwhite-online/loadpath/commits/<sha>/status --jq '.statuses[]|select(.context=="tests / verdict")|.state+" "+.description'`.
  A whole run takes 75 to 95 minutes today; if your commit is red, fix or revert it, do not wait on the next push.
- If a verdict names a group that failed, run that file alone first; do not rerun the whole suite.
- Never skip, loosen or delete a test or a limit to get green (AGENTS.md). Say what you assumed in the commit message.
- **A new test file joins CI by one line in its own first 20 lines**, `# ci-group: study` (any group in
  `.github/workflows/tests.yml`), not by editing the workflow's lists: agents editing those long lines together
  conflict. `tests/test_ci_groups.py` checks it.
- Files many agents touch, so edit with small hunks and rebase often: `docs/NEXT.md`, the gap table in
  `docs/GENERAL-DESIGN.md`, `docs/development-notes/SPEED-LOG.md`. Add a line; do not reflow a table.
- Record a finished item where its evidence lives (the gap table, SPEED-LOG.md, VISION.md) and delete it from NEXT.md.

## Releases

A release is the `publish` workflow run by hand with `sha` set to a commit whose `tests / verdict` is green. It
pins that commit, so **pushes to main during a release are fine**; no one needs to pause. Bump the version in
`pyproject.toml` in a commit of its own and release that commit.

## Cost of a run

Long runs (an hour or more) belong on a machine that is not shared with CI or other agents; launch them detached
(`nohup`, a log file, `--resume`), since a session restart kills child processes. Short work stays in the cloud.
Say how long a check took when you report it, with the box.
