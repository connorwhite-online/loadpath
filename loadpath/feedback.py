"""
Agent feedback: the one loadpath tool that can leave the machine.

An agent that hit a wrong or surprising result, needed a workaround, or
wanted a capability that is missing calls loadpath_feedback. The report is
always saved under LOADPATH_HOME/feedback first (so it survives whatever
happens next), then filed as a GitHub issue on connorwhite-online/loadpath
with the user's own GitHub credentials (the `gh` CLI, else GITHUB_TOKEN /
GH_TOKEN). With no credentials, or dry_run, nothing is sent: the reply holds
the exact issue text and a prefilled new-issue URL the user can open.

What goes in: loadpath's version, Python and platform, the tool and job
kind, the agent's own words, and the failing job's last error line. What
never does: file contents, study documents, meshes. Home directories and
user names are redacted from every string, and the reply shows the exact
title and body that were (or would be) sent.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

REPO = "connorwhite-online/loadpath"
LABEL = "agent-feedback"
CATEGORIES = ("wrong-result", "surprising", "workaround", "missing-capability", "error", "docs", "other")
_MAX_FIELD = 2000
_MAX_URL_BODY = 5500


def redact(text: str) -> str:
    """Home directories, user names and obvious secrets out of a string."""
    text = str(text)
    home = os.path.expanduser("~")
    user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
    if home and home not in ("/", "~"):
        text = text.replace(home, "~")
    text = re.sub(r"(/Users|/home)/[^/\s\"']+", r"\1/<user>", text)
    text = re.sub(r"([A-Za-z]:\\Users\\)[^\\\s\"']+", r"\1<user>", text)
    if len(user) > 2:
        text = re.sub(re.escape(user), "<user>", text)
    text = re.sub(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})\b", "<token>", text)
    return text


def _clip(text, n=_MAX_FIELD) -> str:
    text = redact(text).strip()
    return text if len(text) <= n else text[:n] + " …[truncated]"


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("loadpath")
    except Exception:  # noqa: BLE001 - a source checkout
        return "source checkout"


def _job_facts(job_id, home: str) -> dict:
    """Kind, status and the last error line of a job: nothing else of it."""
    if not job_id or any(c not in "0123456789abcdef" for c in str(job_id)):
        return {}
    d = os.path.join(home, str(job_id))
    facts = {"jobId": str(job_id)}
    try:
        with open(os.path.join(d, "job.json")) as fh:
            meta = json.load(fh)
        facts["kind"] = meta.get("kind")
    except (OSError, ValueError):
        return facts
    try:
        with open(os.path.join(d, "progress.jsonl")) as fh:
            last = [ln for ln in fh.read().splitlines() if ln.strip()][-1]
        ev = json.loads(last)
        for k in ("error", "message", "msg", "stage", "event"):
            if isinstance(ev.get(k), str):
                facts["lastEvent"] = _clip(f"{k}: {ev[k]}", 400)
                break
    except (OSError, ValueError, IndexError):
        pass
    return facts


def build_report(summary, category="other", tool=None, expected=None, actual=None, workaround=None,
                 suggestion=None, job_id=None, home=None) -> dict:
    category = category if category in CATEGORIES else "other"
    home = home or os.environ.get("LOADPATH_HOME") or os.path.join(os.path.expanduser("~"), ".loadpath", "jobs")
    summary = _clip(summary, 200).replace("\n", " ")
    if not summary:
        raise ValueError("summary is required: one line saying what went wrong or what is missing")
    fields = {"tool": tool, "expected": expected, "actual": actual, "workaround": workaround,
              "suggestion": suggestion}
    report = {"summary": summary, "category": category,
              "loadpath": _version(), "python": platform.python_version(),
              "platform": f"{platform.system()} {platform.machine()}",
              **{k: _clip(v) for k, v in fields.items() if v}}
    job = _job_facts(job_id, home)
    if job:
        report["job"] = job
    return report


def issue_text(report: dict) -> tuple[str, str]:
    title = f"[agent feedback] {report['summary'][:100]}"
    lines = [f"**Category:** {report['category']}", ""]
    for key, label in (("tool", "Tool"), ("expected", "What the agent expected"), ("actual", "What happened"),
                       ("workaround", "Workaround used"), ("suggestion", "Suggestion")):
        if report.get(key):
            lines += [f"**{label}**", "", report[key], ""]
    if report.get("job"):
        lines += ["**Job**", "", "```json", json.dumps(report["job"], indent=1), "```", ""]
    lines += ["**Environment**", "",
              f"loadpath {report['loadpath']} · Python {report['python']} · {report['platform']}", "",
              "_Filed by an agent through the loadpath_feedback MCP tool. No files or study documents "
              "are attached; paths are redacted._"]
    return title, "\n".join(lines)


def prefilled_url(title: str, body: str) -> str:
    body = body if len(body) <= _MAX_URL_BODY else body[:_MAX_URL_BODY] + "\n…(shortened; the full report is saved locally)"
    q = urllib.parse.urlencode({"title": title, "body": body, "labels": LABEL})
    return f"https://github.com/{REPO}/issues/new?{q}"


def save_report(report: dict, title: str, body: str) -> str:
    base = os.environ.get("LOADPATH_HOME") or os.path.join(os.path.expanduser("~"), ".loadpath", "jobs")
    root = os.path.join(base, "feedback")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}.json")
    with open(path, "w") as fh:
        json.dump({"report": report, "issueTitle": title, "issueBody": body}, fh, indent=1)
    return path


def _file_with_gh(title: str, body: str):
    gh = shutil.which("gh")
    if not gh:
        return None, "no gh CLI"
    r = subprocess.run([gh, "api", "-X", "POST", f"repos/{REPO}/issues", "-f", f"title={title}",
                        "-f", f"body={body}", "-f", f"labels[]={LABEL}", "--jq", ".html_url"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode == 0 and r.stdout.strip().startswith("http"):
        return r.stdout.strip(), None
    return None, (r.stderr or "gh api failed").strip().splitlines()[-1][:200]


def _file_with_token(title: str, body: str):
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        return None, "no GITHUB_TOKEN or GH_TOKEN"
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/issues",
        data=json.dumps({"title": title, "body": body, "labels": [LABEL]}).encode(),
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "User-Agent": "loadpath-feedback"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp).get("html_url"), None
    except Exception as exc:  # noqa: BLE001 - reported, then the prefilled URL is the way out
        return None, f"{type(exc).__name__}: {exc}"[:200]


def send(summary, category="other", tool=None, expected=None, actual=None, workaround=None, suggestion=None,
         job_id=None, dry_run=False) -> dict:
    report = build_report(summary, category, tool, expected, actual, workaround, suggestion, job_id)
    title, body = issue_text(report)
    saved = save_report(report, title, body)
    out = {"ok": True, "saved": saved, "issue": {"title": title, "body": body, "repo": REPO, "label": LABEL}}
    url = prefilled_url(title, body)
    if dry_run:
        out.update(sent=False, next="dry run: nothing was sent. Call again without dry_run to file this issue, "
                                    "or give the user newIssueUrl to file it themselves.", newIssueUrl=url)
        return out
    issue, why = _file_with_gh(title, body)
    if not issue:
        issue, why2 = _file_with_token(title, body)
        why = f"{why}; {why2}"
    if issue:
        out.update(sent=True, issueUrl=issue, next="Filed. Carry on with the user's task.")
    else:
        out.update(sent=False, newIssueUrl=url, reason=why,
                   next="Not filed (no usable GitHub credentials). The report is saved at `saved`; give the "
                        "user newIssueUrl if they want to file it. Carry on with the user's task.")
    return out
