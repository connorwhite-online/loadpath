"""
Which CI jobs a change needs.

With about twenty agents pushing to main, a full run on every push (32 jobs, 75 to 95 minutes on 2026-12-31) cannot
finish before the next push replaces it. A push instead runs the test groups its change can reach, and a full run
(every group, every tutorial) runs nightly and before a release. Reaching is by imports: a changed loadpath module
reaches every module that imports it, directly or through others, and every test file that imports any of those.

    python .github/scripts/ci_plan.py BASE HEAD       # changed files from git diff BASE HEAD
    python .github/scripts/ci_plan.py --full          # everything
    python .github/scripts/ci_plan.py --files a b ... # the same for a given list of changed files

A change reaches the modules that import it, and those that import them (DEPTH 2); a deeper reach is left to the
nightly full run.

Prints one JSON line: {"full": bool, "groups": [...], "tutorials": bool, "macos": bool, "editor": bool,
"fastrender": bool, "why": "..."}. A group is a `group:` of the tests job in .github/workflows/tests.yml, with files
listed there or marked `# ci-group: NAME` in the test file.

It errs wide: a changed file it does not understand (data, workflow, packaging) plans everything. A test that starts
loadpath in a subprocess counts as depending on `__main__` and `mcp_server`, which import almost everything. What it
cannot see is a module reached by a string name (importlib); the nightly run is what catches that.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = "loadpath"
# changing these runs every tutorial (they drive the CLI and the MCP server end to end)
TUTORIAL_CORE = {"loadpath.__main__", "loadpath.mcp_server", "loadpath.study", "loadpath.spec", "loadpath.quick",
                 "loadpath.schema"}
DEPTH = 2
HUBS = {f"{PKG}.__main__", f"{PKG}.mcp_server", PKG}
SPECIAL = {"tests/test_editor.py": "editor", "tests/test_fastrender.py": "fastrender", "tests/test_pools.py": "macos"}


def _module(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(path: Path, mod: str, known: set[str]) -> set[str]:
    """Modules of the package that `path` imports anywhere in its text (also inside functions)."""
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError):
        return set()
    is_pkg = path.name == "__init__.py"
    base = mod.split(".") if is_pkg else mod.split(".")[:-1]
    out: set[str] = set()

    def add(name: str):
        # the module itself, and its parents (importing a.b.c runs a and a.b)
        parts = name.split(".")
        for i in range(2, len(parts) + 1):     # not the root package: its __init__ is no dependency
            if ".".join(parts[:i]) in known:
                out.add(".".join(parts[:i]))

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                add(a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                b = base[: len(base) - (n.level - 1)] if n.level > 1 else base
                prefix = ".".join(b + ([n.module] if n.module else []))
            else:
                prefix = n.module or ""
            if not prefix:
                continue
            add(prefix)
            for a in n.names:
                add(prefix + "." + a.name)
    return out


def _groups():
    """({test file: group}, [all groups]) from tests.yml's matrix, the `# ci-group:` markers and the other jobs."""
    import yaml
    wf = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())
    where: dict[str, str] = {}
    names = []
    for g in wf["jobs"]["tests"]["strategy"]["matrix"]["include"]:
        names.append(g["group"])
        for key in ("files", "pytest"):
            for f in str(g.get(key, "")).split():
                where[f] = g["group"]
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        for line in p.read_text().splitlines()[:20]:
            m = re.fullmatch(r"# ci-group: (\w+)\s*", line)
            if m:
                where[f"tests/{p.name}"] = m.group(1)
    return where, names


def plan(changed: list[str], full: bool = False) -> dict:
    where, names = _groups()
    everything = {"full": True, "groups": names, "tutorials": True, "macos": True, "editor": True, "fastrender": True}
    if full:
        return {**everything, "why": "full run asked for"}
    mods = {}
    for p in sorted((ROOT / PKG).rglob("*.py")):
        mods[_module(p)] = p
    known = set(mods)
    reverse: dict[str, set[str]] = {m: set() for m in known}
    for m, p in mods.items():
        for d in _imports(p, m, known):
            if d != m:
                reverse[d].add(m)
    tests = {f"tests/{p.name}": p for p in sorted((ROOT / "tests").glob("test_*.py"))}
    test_imports = {t: _imports(p, _module(p), known) for t, p in tests.items()}
    for t, p in tests.items():       # a subprocess starts the CLI or the server
        text = p.read_text()
        if re.search(r"subprocess|__main__|\"-m\", *\"loadpath|-m loadpath|mcp_server|stdio_client", text):
            test_imports[t] |= {f"{PKG}.__main__", f"{PKG}.mcp_server"} & known

    hit_mods: set[str] = set()
    hit_tests: set[str] = set()
    tutorials = False
    why = []
    for f in changed:
        if f.startswith(f"{PKG}/") and f.endswith(".py"):
            m = _module(ROOT / f)
            if m not in known:
                return {**everything, "why": f"{f} is not a known module"}
            hit_mods.add(m)
        elif f.startswith("tests/") and re.fullmatch(r"tests/test_\w+\.py", f):
            hit_tests.add(f)
        elif f.startswith("tests/") or f.startswith(PKG + "/"):
            return {**everything, "why": f"{f}: a data or helper file"}
        elif f.startswith("docs/tutorials/"):
            tutorials = True
            hit_tests.add("tests/test_doc_claims.py")
        elif f.endswith(".md") or f.startswith("docs/") or f in ("LICENSE", ".gitignore"):
            hit_tests.add("tests/test_doc_claims.py")
        elif f.startswith("schema/"):
            return {**everything, "why": f"{f}: read by tests"}
        elif f.startswith(("bench/", "examples/")):
            return {**everything, "why": f"{f}: not mapped to tests"}
        else:
            return {**everything, "why": f"{f}: packaging, workflow or unknown"}
    # importers, and their importers (DEPTH levels). Further out the chain runs through study.py and the CLI into
    # nearly every module, so a leaf module's change would plan the whole suite; the nightly full run covers the rest.
    # __main__, mcp_server and the package root are reached but not followed.
    closure = set(hit_mods)
    frontier = set(hit_mods)
    for _ in range(DEPTH):
        nxt = set()
        for m in frontier:
            for r in reverse.get(m, ()):
                if r not in closure:
                    closure.add(r)
                    if r not in HUBS:
                        nxt.add(r)
        frontier = nxt
    for t, imps in test_imports.items():
        if imps & closure:
            hit_tests.add(t)
    if closure & TUTORIAL_CORE:
        tutorials = tutorials or bool(hit_mods & TUTORIAL_CORE)
    groups = sorted({where[t] for t in hit_tests if t in where and where[t] in names})
    # test_editor, test_fastrender and test_tutorials run in jobs of their own; test_pools also in a group
    unplaced = sorted(t for t in hit_tests if t not in where and t not in SPECIAL and t != "tests/test_tutorials.py")
    flags = {v: k in hit_tests for k, v in SPECIAL.items()}
    tutorials = tutorials or "tests/test_tutorials.py" in hit_tests
    why = f"{len(changed)} changed file(s) reach {len(hit_tests)} test file(s)"
    if unplaced:
        why += f"; in no group (run the whole suite): {unplaced[:5]}"
        return {**everything, "why": why}
    return {"full": False, "groups": groups, "tutorials": tutorials, **flags, "why": why}


def main(argv):
    if argv[:1] == ["--full"]:
        out = plan([], full=True)
    elif argv[:1] == ["--files"]:
        out = plan(argv[1:])
    elif len(argv) == 2:
        diff = subprocess.run(["git", "diff", "--name-only", argv[0], argv[1]], cwd=ROOT, capture_output=True,
                              text=True)
        if diff.returncode:
            out = {**plan([], full=True), "why": "no diff available"}
        else:
            changed = [f for f in diff.stdout.split() if f]
            out = plan(changed) if changed else {**plan([], full=True), "why": "empty diff"}
    else:
        sys.exit(__doc__)
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
