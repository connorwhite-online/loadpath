"""
What each loadpath module is for, read from the modules' own docstrings (the
first sentence), so the map of the code can't drift from the code:

    python -m loadpath.modules              # every module, one line each
    python -m loadpath.modules fem mg       # modules whose name contains any of these, with the full docstring
"""
import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def docstrings():
    """{module name: docstring} for every loadpath/*.py (and subpackage __init__) module."""
    out = {}
    for p in sorted(HERE.rglob("*.py")):
        rel = p.relative_to(HERE)
        if p.name == "__init__.py" and len(rel.parts) == 1:
            continue
        name = ".".join(rel.with_suffix("").parts[:-1] if p.name == "__init__.py" else rel.with_suffix("").parts)
        out[name] = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or ""
    return out


def first_sentence(doc, limit=170):
    para = " ".join(doc.strip().split("\n\n")[0].split())
    m = re.match(r"(.+?\.)(\s|$)", para)
    s = m.group(1) if m else para
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def main(argv):
    docs = docstrings()
    if argv:
        for name, doc in docs.items():
            if any(a in name for a in argv):
                print(f"== {name}\n{doc}\n")
        return 0
    for name, doc in docs.items():
        print(f"{name:28s} {first_sentence(doc)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
