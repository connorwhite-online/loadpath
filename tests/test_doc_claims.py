"""
Claims in the agent-facing text are held to the code, so they can't rot:

- every backticked tool name, `loadpath <command>`, LOADPATH_* variable, repo path
  and relative link in any markdown file resolves (bench/docaudit.py `stale`);
- every loadpath module has a docstring (python -m loadpath.modules is the
  map of the code; there is no hand-kept architecture table);
- README.md's study field table is generated from the study schema and lists
  every field (python -m loadpath.schema --reference);
- the report keys README.md's "Reading the report" names exist in the code;
- the always-read files stay under a byte budget (docs/ is read on demand).

Run: `python3 tests/test_doc_claims.py` (a few seconds).
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("docaudit", ROOT / "bench" / "docaudit.py")
docaudit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(docaudit)

# bytes: what an agent reads at the start of a session or through loadpath_guide
BUDGET = {"README.md": 8_000, "AGENTS.md": 3_000}


def test_no_stale_claims():
    corpus, cmds, tools = docaudit.code_corpus(), docaudit.cli_commands(), docaudit.mcp_tools()
    bad = []
    for p in docaudit.tracked():
        bad += [f"{p}:{n}: {kind} {tok}" for n, kind, tok in docaudit.stale(p, corpus, cmds, tools)]
    assert not bad, "claims no code backs:\n" + "\n".join(bad)


def test_every_module_has_a_docstring():
    from loadpath import modules
    missing = [n for n, d in modules.docstrings().items() if len(modules.first_sentence(d)) < 20]
    assert not missing, f"modules with no docstring (what is it for?): {missing}"


def test_readme_field_table_is_generated_and_complete():
    from loadpath.schema import STUDY_SCHEMA, reference
    text = (ROOT / "loadpath" / "README.md").read_text()
    assert reference() in text, "loadpath/README.md's field table is stale: python -m loadpath.schema --reference"
    for key in STUDY_SCHEMA["properties"]:
        if not key.startswith("_"):
            assert STUDY_SCHEMA["properties"][key].get("description"), f"study field {key} has no description in data/study_docs.json"


def test_report_keys_named_in_the_readme_exist():
    text = (ROOT / "loadpath" / "README.md").read_text()
    sec = text.split("## Reading the report")[1].split("\n## ")[0]
    corpus = docaudit.code_corpus()
    missing = sorted({k for k in re.findall(r"`([a-z]+[A-Z][A-Za-z0-9]*)`", sec) if k not in corpus})
    assert not missing, f"README names report keys no code writes: {missing}"


def test_always_read_files_stay_in_budget():
    over = {f: (len((ROOT / f).read_bytes()), b) for f, b in BUDGET.items() if len((ROOT / f).read_bytes()) > b}
    assert not over, f"over their byte budget (move detail into code, a test or a docs/ page): {over}"


def test_next_doc_is_fresh_and_its_gap_numbers_exist():
    """docs/NEXT.md is where agents pick work: it must be reviewed within 60 days and cite real gaps."""
    import datetime
    text = (ROOT / "docs" / "NEXT.md").read_text()
    m = re.search(r"Last reviewed: (\d{4}-\d{2}-\d{2})", text)
    assert m, "docs/NEXT.md needs a 'Last reviewed: YYYY-MM-DD' line"
    age = (datetime.date.today() - datetime.date.fromisoformat(m.group(1))).days
    assert age <= 60, f"docs/NEXT.md was last reviewed {age} days ago: re-check it against SPEED-LOG.md and the gap table"
    table = (ROOT / "docs" / "GENERAL-DESIGN.md").read_text()
    rows = set(re.findall(r"^\| (\w+) \|", table, re.M))
    cited = set(re.findall(r"\(gaps? (\d+\w?)\)|gap (\d+\w?)\b", text))
    ids = {a or b for a, b in cited}
    assert ids <= rows, f"docs/NEXT.md cites gaps missing from GENERAL-DESIGN.md: {sorted(ids - rows)}"


def test_the_registry_listing_fits_the_registry_and_the_release():
    """server.json is what the MCP registry takes: the description is at most 100 characters (0.1.11's listing was
    refused with a 422 for 125), and every version in it is pyproject's, which publish-mcp lists."""
    import json
    server = json.loads((ROOT / "server.json").read_text())
    assert len(server["description"]) <= 100, (len(server["description"]), server["description"])
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    versions = {server["version"], *(p["version"] for p in server.get("packages", []))}
    assert versions == {version}, (versions, version)


TESTS = [test_next_doc_is_fresh_and_its_gap_numbers_exist, test_no_stale_claims, test_every_module_has_a_docstring, test_readme_field_table_is_generated_and_complete,
         test_report_keys_named_in_the_readme_exist, test_always_read_files_stay_in_budget,
         test_the_registry_listing_fits_the_registry_and_the_release]


def main():
    failures = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
    if failures:
        sys.exit(1)
    print(f"\nall {len(TESTS)} passed")


if __name__ == "__main__":
    main()
