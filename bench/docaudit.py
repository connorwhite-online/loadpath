"""
Inventory and claim audit of every piece of agent-facing text in the repo.

Agent-facing text = markdown (README, SKILL.md, docs/, per-folder READMEs), the
MCP server's instructions and the plugin manifest. For each file this lists its
size, and for each section the share of its sentences that are

  generated   inside a `<!-- ...generated... -->` region a test keeps current
  restates    names code (every backticked token resolves to a symbol, flag,
              command, schema field or file) and carries no judgment wording:
              the code already says it, delete the prose
  enforceable normative wording ("must", "never", "always", "do not") on a
              token that resolves to code: a lint or test can hold it
  judgment    normative or advisory wording with nothing in code to check
  narrative   everything else (results, history, motivation)

The split is heuristic (wording and token resolution, no model in the loop);
`stale()` is exact: backticked paths, `loadpath <command>` names, MCP tool
names, env vars and `--flags` after a `loadpath` command that no code defines.
tests/test_doc_claims.py runs `stale()` on every file, so a claim that rots
fails CI instead of misleading an agent.

    python bench/docaudit.py                 # table, largest files first
    python bench/docaudit.py --sections F    # per-section breakdown of file F
    python bench/docaudit.py --stale         # unresolved claims
    python bench/docaudit.py --json out.json
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NORMATIVE = re.compile(r"\b(must|never|always|do not|don't|should|only when|required|forbidden|avoid|prefer|"
                       r"instead of|rather than|refuses|is refused|fails if)\b", re.I)
JUDGMENT = re.compile(r"\b(should|prefer|avoid|rather than|instead of|because|trade-?off|when in doubt|"
                      r"judg|defensible|reasonable|usually|typically|most of|worth|ask only)\b", re.I)
GEN = re.compile(r"generated", re.I)
GEN_OPEN = re.compile(r"<!--[^>]*generated[^>]*-->", re.I)


def tracked(patterns=("*.md",)):
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    # tests/data holds real-world input files (shopping lists etc.), not claims of ours
    return [Path(f) for f in out if f.endswith(".md") and not f.startswith("tests/data/") and (ROOT / f).exists()]


def code_corpus():
    """All code and schema text a doc claim can resolve against."""
    parts = []
    for f in subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n"):
        if f.endswith((".py", ".json", ".toml", ".yml", ".html")) and not f.startswith(("tests/data/", "docs/")):
            try:
                parts.append((ROOT / f).read_text(errors="ignore"))
            except OSError:
                pass
    return "\n".join(parts)


def cli_commands():
    """Names of the `loadpath` subcommands, read from the parser itself."""
    src = (ROOT / "loadpath" / "__main__.py").read_text()
    return set(re.findall(r"add_parser\(\s*\"([a-z0-9-]+)\"", src)) | set(re.findall(r"add_parser\(\s*'([a-z0-9-]+)'", src))


def mcp_tools():
    return set(re.findall(r"def (loadpath_[a-z_]+)\(", (ROOT / "loadpath" / "mcp_server.py").read_text()))


def sections(text):
    """[(heading, body)] with the preamble under ''."""
    parts = re.split(r"(?m)^(#{1,4} .*)$", text)
    out = [("", parts[0])]
    for i in range(1, len(parts), 2):
        out.append((parts[i], parts[i + 1]))
    return out


def sentences(body):
    body = re.sub(r"```.*?```", " ", body, flags=re.S)
    body = re.sub(r"(?m)^\|.*\|\s*$", " ", body)
    return [s.strip() for s in re.split(r"(?<=[.!?:])\s+|\n\s*\n|\n[-*] ", body) if len(s.strip()) > 25]


def _tokens(s):
    return re.findall(r"`([^`\n]+)`", s)


def _resolves(tok, corpus, cmds):
    t = tok.strip()
    if re.fullmatch(r"[\w./-]+\.(py|md|json|yml|toml|html|stl|step)", t):
        return any((ROOT / base / t).exists() for base in ("", "docs", "loadpath", "examples"))
    m = re.match(r"loadpath ([a-z0-9-]+)", t)
    if m:
        return m.group(1) in cmds
    w = re.match(r"[-\w.]+", t)
    return bool(w) and w.group(0).strip(".") in corpus


def classify(text, corpus, cmds, gen_regions=None):
    """Counter of sentence classes for one section body."""
    c = Counter()
    for s in sentences(text):
        toks = _tokens(s)
        res = [_resolves(t, corpus, cmds) for t in toks]
        norm = bool(NORMATIVE.search(s))
        if toks and all(res) and not JUDGMENT.search(s):
            c["enforceable" if norm else "restates"] += 1
        elif norm or JUDGMENT.search(s):
            c["judgment"] += 1
        else:
            c["narrative"] += 1
    return c


def stale(path, corpus=None, cmds=None, tools=None):
    """Unresolved claims in one markdown file: [(line, kind, token)]."""
    corpus = corpus if corpus is not None else code_corpus()
    cmds = cmds if cmds is not None else cli_commands()
    tools = tools if tools is not None else mcp_tools()
    text = (ROOT / path).read_text()
    bad = []
    in_fence = False
    for n, line in enumerate(text.split("\n"), 1):
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        for tok in re.findall(r"`([^`\n]+)`", line):
            t = tok.strip()
            if re.fullmatch(r"loadpath_[a-z_]+", t) and t not in tools:
                bad.append((n, "tool", t))
            m = re.match(r"loadpath ([a-z][a-z0-9-]+)\b", t)
            if m and m.group(1) not in cmds and m.group(1) not in {"mcp"}:
                bad.append((n, "command", t))
            if re.fullmatch(r"LOADPATH_[A-Z0-9_]+", t) and t not in corpus:
                bad.append((n, "env", t))
            if re.fullmatch(r"(loadpath|bench|examples|tests|schema|skills)/[\w./-]+\.(py|json|md)", t):
                if not (ROOT / t).exists():
                    bad.append((n, "path", t))
            if re.fullmatch(r"docs/[\w./-]+\.md", t) and not (ROOT / t).exists():
                bad.append((n, "path", t))
            m = re.match(r"loadpath [a-z][a-z0-9-]+ .*?(--[a-z][a-z0-9-]+)", t)
            if m and m.group(1) not in corpus:
                bad.append((n, "flag", m.group(1)))
        for m in re.finditer(r"\]\((?!https?:|#|mailto:)([^)\s#]+)", line):
            p = (ROOT / path).parent / m.group(1)
            if not p.exists():
                bad.append((n, "link", m.group(1)))
    return bad


def inventory():
    corpus, cmds = code_corpus(), cli_commands()
    rows = []
    seen = {}
    for p in tracked():
        t = (ROOT / p).read_text()
        h = hash(t)
        dup = seen.get(h)
        seen.setdefault(h, str(p))
        cls = Counter()
        gen_bytes = 0
        for head, body in sections(t):
            if GEN_OPEN.search(body):
                gen_bytes += len(body.encode())
                continue
            cls.update(classify(body, corpus, cmds))
        rows.append({"file": str(p), "bytes": len(t.encode()), "duplicateOf": dup, "generatedBytes": gen_bytes,
                     "sentences": dict(cls), "stale": len(stale(p, corpus, cmds))})
    return rows


def main(argv):
    if "--stale" in argv:
        corpus, cmds, tools = code_corpus(), cli_commands(), mcp_tools()
        n = 0
        for p in tracked():
            for line, kind, tok in stale(p, corpus, cmds, tools):
                print(f"{p}:{line}: {kind}: {tok}")
                n += 1
        print(n, "unresolved")
        return 1 if n else 0
    if "--sections" in argv:
        f = argv[argv.index("--sections") + 1]
        corpus, cmds = code_corpus(), cli_commands()
        for head, body in sections((ROOT / f).read_text()):
            print("%7d  %-60s %s" % (len(body.encode()), head[:60], dict(classify(body, corpus, cmds))))
        return 0
    rows = inventory()
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1))
    rows.sort(key=lambda r: -r["bytes"])
    tot = Counter()
    print("%8s  %-52s %5s %s" % ("bytes", "file", "stale", "restates/enforceable/judgment/narrative"))
    for r in rows:
        s = r["sentences"]
        tot.update(s)
        print("%8d  %-52s %5d %s%s" % (r["bytes"], r["file"][:52], r["stale"],
              "/".join(str(s.get(k, 0)) for k in ("restates", "enforceable", "judgment", "narrative")),
              "  DUPLICATE of " + r["duplicateOf"] if r["duplicateOf"] else ""))
    print("%8d  %d files; sentences %s" % (sum(r["bytes"] for r in rows), len(rows), dict(tot)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
