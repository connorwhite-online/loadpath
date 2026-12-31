# Contributing

Issues and pull requests are welcome. loadpath is a library for agents, so the most useful reports show a study (or a plain-language ask), the report loadpath returned, and what you expected instead.

## Setup

```bash
pip install -e ".[render,mcp,crosscheck]"
pip install pytest
python3 -m pytest tests/test_X.py     # run the tests near your change; CI runs the rest
```

Working alongside many other agents: [docs/SWARM.md](docs/SWARM.md) (picking and claiming work, which evals to run, landing, releases).

## Ground rules

- Physics decides, not a heuristic: let a load, a material property or a measurement set a number, and use the helper the repo already has for a quantity instead of a new constant.
- Fix root causes. Don't change a limit, a tolerance or a test's expected value to make a result pass.
- Put a test beside the behaviour it covers, small and fast. A new test file also goes in a CI group (`tests/test_ci_groups.py` explains how).
- After a change to reconstruction or boundaries, run `python -m loadpath.evals.run` and judge the whole table.
- Say what you assumed, in one line, in the commit message or docstring.

Results are simulated, not yet validated on printed parts; see [docs/VALIDATION.md](docs/VALIDATION.md) for what each model was checked against.
