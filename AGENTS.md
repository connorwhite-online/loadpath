# loadpath

Agent-driven generative design for printed parts: JSON study in (interfaces, keep-outs, loads, material, process), verified lightest part out. Python package in `loadpath/`, run via the CLI (`python -m loadpath`) or the local MCP server (`loadpath mcp`).

Setup: `pip install -e ".[render,mcp,crosscheck]"`. Run one test file with `python3 tests/test_X.py`; run only the tests near your change, CI runs the rest. Checks hold the details (schema fields, doc claims, CI groups, MCP surface); read their failure messages instead of looking for rules here.

What no check catches:

- Physics decides, not a heuristic: no arbitrary shapes, boxes or constants where a load, a material property or a measurement should set the number. Use the helper the repo already has for a quantity rather than a new constant, and say in the module docstring what a model was checked against.
- Fix root causes. Never change a limit, a tolerance or a test's expected value to make a result pass; the validator decides.
- Never tune on the held-out benchmark (`loadpath/evals/heldout`).
- A test goes beside the behaviour it covers, small and fast; a new test file also goes in a CI group (`tests/test_ci_groups.py` says how).
- Say what you assumed, in one line, where the next reader will look (the commit message or the docstring), not in a new doc.
