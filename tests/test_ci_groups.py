"""
Every test file runs somewhere in CI. The tests job (.github/workflows/
tests.yml) runs the files its matrix groups list, so a file left out of
every group is never run, and on 2026-11-12 57 were, three of them red for
days. This holds every tests/ file to a place in the workflows, and every
test in it to being found there: run by pytest, not by the file's own list
of tests (on 2026-12-27 those lists left out 101), and not replaced by a
later test of the same name.

Run: `python3 tests/test_ci_groups.py` (a second).
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
# helpers the tests import, not tests of their own
NOT_TESTS = {"_eval_worker.py"}


def _listed():
    """{file name: [(workflow, key)]} for every tests/*.py a workflow names."""
    out = {}
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        key = None
        for line in wf.read_text().splitlines():
            if line.lstrip().startswith("#"):
                continue
            m = re.match(r"\s*-?\s*([A-Za-z_]+):", line)
            if m:
                key = m.group(1)
            for f in re.findall(r"tests/([A-Za-z0-9_]+\.py)", line):
                out.setdefault(f, []).append((wf.name, key))
    return out


def _marked():
    """{file name: group} for tests/*.py with a `# ci-group: NAME` line in its first 20 lines (a file joins a
    group there instead of by an edit to tests.yml, so agents adding tests at once do not collide)."""
    out = {}
    for p in (ROOT / "tests").glob("*.py"):
        for line in p.read_text().splitlines()[:20]:
            m = re.fullmatch(r"# ci-group: (\w+)\s*", line)
            if m:
                out[p.name] = m.group(1)
    return out


def _groups():
    return set(re.findall(r"^\s*- group: (\w+)", (WORKFLOWS / "tests.yml").read_text(), re.M))


def test_a_marked_file_names_a_real_group_and_is_not_also_listed():
    listed, marked = _listed(), _marked()
    bad = {f: g for f, g in marked.items() if g not in _groups()}
    assert not bad, f"`# ci-group:` names a group tests.yml does not have: {bad}"
    both = sorted(f for f in marked if f in listed)
    assert not both, f"named by `# ci-group:` and listed in a workflow, so it would run twice: {both}"


def test_every_test_file_is_in_a_ci_group():
    listed = {**_listed(), **{f: [("marker", "ci-group")] for f in _marked()}}
    files = sorted(p.name for p in (ROOT / "tests").glob("*.py") if p.name not in NOT_TESTS)
    missing = [f for f in files if f not in listed]
    assert not missing, ("in no CI group (add each to a group in .github/workflows/tests.yml that stays "
                         f"under ~20 minutes): {missing}")
    gone = sorted(f for f in listed if not (ROOT / "tests" / f).exists())
    assert not gone, f"the workflows name test files that do not exist: {gone}"


def _tests(path):
    """The names of a file's top-level test functions, in order, repeats kept."""
    return [n.name for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")]


def test_every_test_in_a_file_is_run():
    # `python tests/X.py`, or the groups' loop over $FILES without pytest, runs what X's own list names
    own = []
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        for line in wf.read_text().splitlines():
            m = re.search(r"python3? +[\"']?(tests/(\w+\.py)|\$f\b)", line)
            if m and not line.lstrip().startswith("#") and (m.group(2) is None or _tests(ROOT / m.group(1))):
                own.append(f"{wf.name}: {line.strip()}")
    assert not own, f"runs only the tests a file lists itself (use python -m pytest FILE): {own}"
    twice = {p.name: sorted({t for t in ts if ts.count(t) > 1})
             for p in (ROOT / "tests").glob("*.py") if len(set(ts := _tests(p))) < len(ts)}
    assert not twice, f"two tests of one name, so the first never runs: {twice}"


def test_a_file_runs_in_one_group_only():
    twice = {f: w for f, w in _listed().items() if len([k for _, k in w if k in ("files", "pytest")]) > 1}
    assert not twice, f"listed in more than one group: {twice}"


TESTS = [test_a_marked_file_names_a_real_group_and_is_not_also_listed, test_every_test_file_is_in_a_ci_group, test_every_test_in_a_file_is_run,
         test_a_file_runs_in_one_group_only]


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
