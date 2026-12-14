"""`loadpath edit`: one verb for changing a design that already exists (docs/REBUILD.md, docs/SURFACE-EDIT.md).

A study edit (a load, a material, a keep-out) goes to rebuild.rebuild, which picks noop, keep, step (warm when
loadpath.warmmap exists, which rebuild itself uses) or cold. A surface edit (`handles`: moves of control handles
on a resurface output) goes to loadpath.surfedit.edit_surface(prev_out, edits, out), a local refit of the faces the
handles touch. Nothing here decides a number; it only routes. Assumed: a surface output is a .step with the
resurface report .json beside it, or a folder holding one, and holds no study.json/report.json.
"""
from __future__ import annotations

import glob
import os


def is_surface_output(prev: str) -> bool:
    """True when PREV is a resurface result (STEP + report json) rather than a study run folder."""
    if os.path.isfile(prev):
        return prev.lower().endswith((".step", ".stp"))
    if not os.path.isdir(prev):
        return False
    if os.path.exists(os.path.join(prev, "study.json")) or os.path.exists(os.path.join(prev, "report.json")):
        return False
    return bool(glob.glob(os.path.join(prev, "*.step")) + glob.glob(os.path.join(prev, "*.stp")))


def edit(prev: str, study: str | None, out: str, edits: list | None = None, handles: list | None = None,
         **rebuild_kw) -> dict:
    """Route an edit to the study rebuild or the surface refit. `handles` always means a surface edit."""
    if handles:
        if study is not None or edits:
            raise ValueError("give `handles` (surface edit) or study `edits`, not both")
        return edit_surface_output(prev, handles, out)
    if is_surface_output(prev):
        if not edits:
            raise ValueError("PREV is a surface output: give `handles` (the control handles to move), see docs/SURFACE-EDIT.md")
        return edit_surface_output(prev, edits, out)
    from .rebuild import rebuild

    return rebuild(prev, study, out, edits=edits, **rebuild_kw)


def edit_surface_output(prev: str, edits: list, out: str) -> dict:
    try:
        from .surfedit import edit_surface
    except ImportError as exc:
        raise ValueError(f"surface edits need loadpath.surfedit, which is not installed in this build ({exc})") from exc
    try:
        return edit_surface(prev, edits, out)
    except RuntimeError as exc:                  # a missing OpenCascade or an unreadable STEP: a clear error, not a crash
        raise ValueError(f"the surface edit could not run: {exc}") from exc
